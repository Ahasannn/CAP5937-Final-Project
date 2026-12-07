"""Predict the accuracy of an LLM collaboration graph before execution."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from placements import execution_graph
from graph_utils import wl_features
from design import ROOT
from predict import features, write_csv

DATA = ROOT / "data/collab-graphs"
OUT = ROOT / "results/model"
SEED = 5937
RIDGE = [{"alpha": a} for a in (1, 10, 100)]
GRID = {"Training mean": [{}], "Final checkpoint": RIDGE, "Wiring only": RIDGE, "Model counts and final": RIDGE,
        "Graph ridge": RIDGE, "Extra Trees": [{"leaf": l,"fraction": f} for l in (2,6) for f in (.6,1.)],
        "Gradient boosting": [{"depth": d,"rate": r} for d in (1,2,3) for r in (.03,.1)],
        "Neighborhood ridge": [{"rounds": r, "alpha": a} for r in (1,2) for a in (.1,1,10)]}
GRAPH_MODELS = ("Graph ridge","Extra Trees","Gradient boosting","Neighborhood ridge")
ERROR_TOLERANCES_PP = (2, 5)


def encode(graphs, name, params, pool):
    if name == "Neighborhood ridge":
        return [wl_features(g,params["rounds"]) for g in graphs]
    view = {"Final checkpoint":"readout","Wiring only":"structure","Model counts and final":"models"}.get(name,"full")
    return [features(g,view,pool) for g in graphs]


def fit_model(name, params, x, y, sample_weight=None):
    if name == "Training mean":
        return float(y.mean())
    if name == "Extra Trees":
        estimator = ExtraTreesRegressor(n_estimators=params.get("trees", 160),min_samples_leaf=params["leaf"],max_features=params["fraction"],
                                        n_jobs=3,random_state=SEED)
    elif name == "Gradient boosting":
        estimator = GradientBoostingRegressor(n_estimators=120,max_depth=params["depth"],learning_rate=params["rate"],random_state=SEED)
    else:
        estimator = Ridge(alpha=params["alpha"],solver="lsqr",tol=1e-7) if name=="Neighborhood ridge" else Ridge(alpha=params["alpha"])
    scale = Normalizer() if name == "Neighborhood ridge" else StandardScaler()
    pipeline = make_pipeline(DictVectorizer(sparse=name=="Neighborhood ridge"),scale,estimator)
    fit_args = {} if sample_weight is None else {pipeline.steps[-1][0] + "__sample_weight": sample_weight}
    return pipeline.fit(x, y, **fit_args)


def predict(model, x):
    if isinstance(model,float):
        return np.full(len(x),model)
    return model.predict(x).clip(0,1)


def score(prediction, truth):
    absolute_error_pp = np.abs(prediction - truth) * 100
    # Preserve ties when ranking floating-point predictions.
    ranked = np.round(prediction, 12)
    rho = float(spearmanr(ranked,truth).statistic) if np.ptp(ranked)>0 and np.ptp(truth)>0 else None
    summary = dict(
        mae_pp=100 * mean_absolute_error(truth, prediction),
        rmse_pp=100 * root_mean_squared_error(truth, prediction),
        r2=float(r2_score(truth, prediction)) if np.ptp(truth) > 0 else None,
        spearman=rho,
    )
    for tolerance in ERROR_TOLERANCES_PP:
        # Round away floating-point noise at the inclusive boundary.
        within = np.round(absolute_error_pp, 12) <= tolerance
        summary[f"within_{tolerance}_pp_pct"] = 100 * float(within.mean())
    return summary


def structure_folds(train):
    shape_family = {g["shape"]:g["family"] for g in train}
    shape_order = list(shape_family)
    splits = []
    for _, held in StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED).split(shape_order,list(shape_family.values())):
        held_shapes = {shape_order[j] for j in held}
        splits.append(([i for i,g in enumerate(train) if g["shape"] not in held_shapes],
                       [i for i,g in enumerate(train) if g["shape"] in held_shapes]))
    return splits


def fit_candidates(train):
    OUT.mkdir(parents=True, exist_ok=True)
    pool = sorted({n["model"] for g in train for n in g["nodes"]})
    y = np.array([g["measurements"]["dev"]["accuracy"] for g in train])
    splits = structure_folds(train)
    all_cv, fitted, choices = [], {}, {}
    encoded={}
    def train_inputs(name,params):
        key=("graph features" if name in ("Graph ridge","Extra Trees","Gradient boosting") else name,params.get("rounds"))
        if key not in encoded:
            encoded[key]=encode(train,name,params,pool)
        return encoded[key]
    for name, grid in GRID.items():
        candidates = []
        for params in grid:
            x = train_inputs(name,params)
            losses = []
            for a,b in splits:
                estimator = fit_model(name,params,[x[i] for i in a],y[a])
                losses.extend(abs(predict(estimator,[x[i] for i in b])-y[b])*100)
            result = dict(model=name,params=json.dumps(params),cv_mae_pp=float(np.mean(losses)))
            all_cv.append(result)
            candidates.append(result)
        best = min(candidates,key=lambda r:r["cv_mae_pp"])
        choices[name] = best
        params = json.loads(best["params"])
        fitted[name] = fit_model(name,params,train_inputs(name,params),y)
    selected = min(GRAPH_MODELS,key=lambda n:choices[n]["cv_mae_pp"])
    params = json.loads(choices[selected]["params"])
    joblib.dump(dict(name=selected,params=params,pool=pool,model=fitted[selected]),OUT/"predictor.joblib")
    write_csv(OUT/"validation.csv",all_cv)
    (OUT/"selection.json").write_text(json.dumps(dict(selected=selected,choices=choices),indent=2)+"\n")
    return fitted,choices,selected,pool


def evaluate(test, fitted, choices, selected, pool):
    summary, predictions, cohort_metrics = [], [], []
    dev_errors = {}
    for panel in ("dev","main","main-placement"):
        workload="dev" if panel=="dev" else "main"
        rows = [g for g in test if workload in g["measurements"]]
        if panel=="main": rows=[g for g in rows if g["placement"]=="mixed"]
        if panel=="main-placement": rows=[g for g in rows if g["shape"]=="fresh-fork-join-01"]
        truth = np.array([g["measurements"][workload]["accuracy"] for g in rows])
        for name, model in fitted.items():
            pred = predict(model,encode(rows,name,json.loads(choices[name]["params"]),pool))
            summary.append(dict(panel=panel,model=name,graphs=len(rows),**score(pred,truth)))
            if panel=="dev":
                dev_errors[name] = abs(pred-truth)*100
                for cohort in ("uniform","small","mixed","committee"):
                    idx=[j for j,g in enumerate(rows) if g["placement"]==cohort]
                    cohort_metrics.append(dict(placement=cohort,model=name,graphs=len(idx),
                                               **score(pred[idx],truth[idx])))
            for g,p,t in zip(rows,pred,truth):
                predictions.append(dict(panel=panel,graph=g["id"],shape=g["shape"],family=g["family"],model=name,
                                        predicted_pct=100*p,measured_pct=100*t))
    write_csv(OUT/"comparison.csv",summary)
    write_csv(OUT/"placement-errors.csv",cohort_metrics)
    write_csv(OUT/"predictions.csv",predictions)
    rng = np.random.default_rng(SEED)
    comparisons = []
    shape_ids = np.array([g["shape"] for g in test])
    shapes = sorted(set(shape_ids))
    for base in ("Training mean","Final checkpoint","Model counts and final"):
        d = dev_errors[base]-dev_errors[selected]
        blocks = np.array([d[shape_ids==s].mean() for s in shapes])
        boot = rng.choice(blocks,(20000,len(blocks))).mean(axis=1)
        null = (rng.choice([-1,1],(20000,len(blocks)))*blocks).mean(axis=1)
        comparisons.append(dict(baseline=base,gain_pp=blocks.mean(),ci95=np.quantile(boot,[.025,.975]).tolist(),
                                p=(1+np.sum(np.abs(null)>=abs(blocks.mean())-1e-12))/20001))
    prev=0.
    for i,row in enumerate(sorted(comparisons,key=lambda r:r["p"])):
        prev=max(prev,min(1.,(len(comparisons)-i)*row["p"]))
        row["holm_p"]=prev
    (OUT/"paired-tests.json").write_text(json.dumps(comparisons,indent=2)+"\n")
    display = sorted((r for r in summary if r["panel"]=="dev"),key=lambda r:r["mae_pp"])
    fig,ax=plt.subplots(figsize=(7,3.7))
    labels = {"Wiring only": "Graph structure only", "Final checkpoint": "Output model only",
              "Model counts and final": "Model counts and output model"}
    bars=ax.barh([labels.get(r["model"], r["model"]) for r in display],[r["mae_pp"] for r in display],
                 color=["#18736e" if r["model"]==selected else "#8aa6b5" for r in display])
    ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set_xlim(0,max(r["mae_pp"] for r in display)*1.19)
    ax.set_xlabel("Mean absolute error in graph accuracy (percentage points)")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/"heldout-errors.png",dpi=180);plt.close(fig)
    main_rows=[r for r in predictions if r["panel"]=="main" and r["model"]==selected]
    actual=[r["measured_pct"] for r in main_rows]
    estimated=[r["predicted_pct"] for r in main_rows]
    top=max(actual+estimated)+2
    fig,ax=plt.subplots(figsize=(6.1,3.2))
    ax.plot([0,top],[0,top],color="#677b83",lw=1)
    ax.scatter(actual,estimated,s=42,color="#197775",alpha=.82)
    ax.set(xlim=(0,top),ylim=(0,top),xlabel="Measured accuracy on 448 questions (%)",ylabel="Predicted accuracy (%)")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/"main-transfer.png",dpi=180);plt.close(fig)
    print(selected, next(r for r in summary if r["panel"]=="dev" and r["model"]==selected))


def evaluate_family_holdout(graphs):
    """Apply the saved predictor to whole collaboration families excluded from fitting."""
    rows = [g for g in graphs if g["split"] == "family-holdout"]
    if not rows:
        return
    known = {g["family"] for g in graphs if g["split"] in ("train", "test")}
    assert known.isdisjoint(g["family"] for g in rows)
    bundle = joblib.load(OUT / "predictor.joblib")
    inputs = encode(rows, bundle["name"], bundle["params"], bundle["pool"])
    forecast = predict(bundle["model"], inputs)
    truth = np.array([g["measurements"]["dev"]["accuracy"] for g in rows])
    records = [dict(graph=g["id"], shape=g["shape"], family=g["family"], placement=g["placement"],
                    predicted_pct=100*p, measured_pct=100*y) for g,p,y in zip(rows, forecast, truth)]
    write_csv(OUT / "family-holdout-predictions.csv", records)
    groups = [("all", "all", list(range(len(rows))))]
    for field in ("family", "placement"):
        for value in sorted({g[field] for g in rows}):
            groups.append((field, value, [i for i,g in enumerate(rows) if g[field] == value]))
    summary = [dict(group=field, value=value, graphs=len(ix), shapes=len({rows[i]["shape"] for i in ix}),
                    **score(forecast[ix], truth[ix])) for field,value,ix in groups]
    write_csv(OUT / "family-holdout-errors.csv", summary)
    print(summary[0])


def study():
    graphs = [json.loads(line) for line in (DATA/"dataset.jsonl").read_text().splitlines()]
    train = [g for g in graphs if g["split"]=="train"]
    test = [g for g in graphs if g["split"]=="test"]
    assert {g["shape"] for g in train}.isdisjoint(g["shape"] for g in test)
    evaluate(test,*fit_candidates(train))
    evaluate_family_holdout(graphs)


def estimate(graph):
    bundle = joblib.load(OUT / "predictor.joblib")
    graph = execution_graph(graph)
    features(graph, "mean", bundle["pool"])  # Validate the graph before prediction.
    return float(predict(bundle["model"],encode([graph],bundle["name"],bundle["params"],bundle["pool"]))[0])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--family-holdout", action="store_true", help="Evaluate the saved Extra Trees regressor on the six unseen families")
    options.add_argument("--graph",help="graph catalog ID or path to a JSON graph")
    parser.add_argument("--extra-trees",action="store_true",
                        help="with --graph, use the Extra Trees regressor instead of the selected graph neural network")
    args=parser.parse_args(argv)
    if args.family_holdout:
        evaluate_family_holdout([json.loads(line) for line in (DATA/"dataset.jsonl").read_text().splitlines()])
        return
    if not args.graph:
        study()
        return
    path=Path(args.graph)
    row=json.loads(path.read_text()) if path.is_file() else next(
        (g for g in map(json.loads,(DATA/"graphs.jsonl").read_text().splitlines()) if g["id"]==args.graph),None)
    if row is None:
        parser.error("Unknown graph ID")
    if args.extra_trees:
        print(f"{estimate(row):.2%} predicted accuracy on the 56-question development set (Extra Trees)")
    else:
        from graph_network import estimate as network_estimate
        print(f"{network_estimate(row):.2%} predicted accuracy on the 56-question development set")


if __name__=="__main__":
    main()
