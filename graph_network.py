"""Directed graph neural network for collaboration-graph accuracy, and the final model comparison.

Run after accuracy_model.py and regressor_review.py, which fit the baselines and tabular
regressors. This script tunes the graph neural network on the same four
structure-grouped training folds, selects the model with the lowest validation
error among all candidates, and evaluates it against every other model on the
familiar-family test, the six unseen families and the 448-question transfer set.
Test graphs are never used for selection. A wider grid for the two tree
ensembles is evaluated as a sensitivity check.
"""
import argparse
import csv
import json
import time

import networkx as nx
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from accuracy_model import DATA, OUT, SEED, encode, score, structure_folds
from predict import write_csv

DRAWS = 20000
GNN = "Graph neural network"
TREE_GRID = {
    # Wider grids for the sensitivity check; they are not used to select the model.
    "Gradient boosting (wide grid)": [dict(depth=d, rate=r, stages=s)
                                      for d in (3, 4, 5) for r in (.05, .1) for s in (300, 600)],
    "Extra Trees (wide grid)": [dict(leaf=l, fraction=f, trees=320)
                                for l in (1, 2) for f in (.3, .6, 1.)],
}
# Competitors fitted by accuracy_model.py (names as in predictions.csv) plus the lookup baseline from regressor_review.py.
COMPETITORS = ("Training mean", "Final checkpoint", "Wiring only", "Model counts and final", "Assignment lookup",
               "Graph ridge", "Neighborhood ridge", "Gradient boosting", "Extra Trees")
GNN_GRID = [dict(layers=k, lr=lr, hidden=64, epochs=150, dropout=.1)
            for k in (2, 3, 4) for lr in (1e-3, 3e-3)]
GNN_SEEDS = (0, 1, 2)
ROLES = ("propose", "review", "decide")
COHORTS = ("uniform", "small", "mixed", "committee")


# ---------------------------------------------------------------- tree models

def fit_tree(name, params, x, y):
    if name.startswith("Gradient boosting"):
        estimator = GradientBoostingRegressor(n_estimators=params["stages"], max_depth=params["depth"],
                                              learning_rate=params["rate"], random_state=SEED)
    else:
        estimator = ExtraTreesRegressor(n_estimators=params["trees"], min_samples_leaf=params["leaf"],
                                        max_features=params["fraction"], n_jobs=3, random_state=SEED)
    return make_pipeline(DictVectorizer(sparse=False), StandardScaler(), estimator).fit(x, y)


# ------------------------------------------------------------ graph network

def graph_arrays(g, pool):
    """Node features, directed edges and whole-graph statistics available before execution."""
    ids = [n["id"] for n in g["nodes"]]
    index = {u: i for i, u in enumerate(ids)}
    dag = nx.DiGraph()
    dag.add_nodes_from(ids)
    dag.add_edges_from(g["edges"])
    levels = list(nx.topological_generations(dag))
    level = {u: i for i, gen in enumerate(levels) for u in gen}
    depth = len(levels)
    to_output = nx.shortest_path_length(dag.reverse(copy=False), g["output"])
    rows = []
    for n in g["nodes"]:
        u = n["id"]
        model = [float(n["model"] == m) for m in pool]
        role = [float(n["role"] == r) for r in ROLES]
        rows.append(model + role + [float(u == g["output"]), np.log1p(dag.in_degree(u)),
                                    np.log1p(dag.out_degree(u)), level[u] / depth, to_output[u] / depth])
    src = [index[a] for a, _ in g["edges"]]
    dst = [index[b] for _, b in g["edges"]]
    stats = [np.log(len(ids)), np.log1p(len(g["edges"])), depth / 10, max(map(len, levels)) / 10]
    return (np.array(rows, dtype=np.float32), np.array(src), np.array(dst),
            index[g["output"]], np.array(stats, dtype=np.float32))


def gnn_module(torch, nn):
    class DirectedGNN(nn.Module):
        """Message passing with separate weights for predecessors and successors."""

        def __init__(self, f_in, g_in, hidden, layers, dropout, bias):
            super().__init__()
            self.embed = nn.Linear(f_in, hidden)
            self.self_w = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            self.pred_w = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
            self.succ_w = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
            self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Linear(3 * hidden + g_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 1))
            nn.init.constant_(self.head[-1].bias, bias)

        def forward(self, x, src, dst, batch, out_idx, stats):
            n, b = x.shape[0], stats.shape[0]
            h = torch.relu(self.embed(x))
            indeg = torch.bincount(dst, minlength=n).clamp(min=1).unsqueeze(1).float()
            outdeg = torch.bincount(src, minlength=n).clamp(min=1).unsqueeze(1).float()
            for w_self, w_pred, w_succ, norm in zip(self.self_w, self.pred_w, self.succ_w, self.norms):
                from_pred = torch.zeros_like(h).index_add_(0, dst, h[src]) / indeg
                from_succ = torch.zeros_like(h).index_add_(0, src, h[dst]) / outdeg
                h = norm(h + self.drop(torch.relu(w_self(h) + w_pred(from_pred) + w_succ(from_succ))))
            sizes = torch.bincount(batch, minlength=b).clamp(min=1).unsqueeze(1).float()
            mean = torch.zeros(b, h.shape[1]).index_add_(0, batch, h) / sizes
            peak = torch.full((b, h.shape[1]), -1e9).scatter_reduce(
                0, batch.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)
            return self.head(torch.cat([h[out_idx], mean, peak, stats], 1)).squeeze(1)

    return DirectedGNN


class GraphNetwork:
    """Seed ensemble of directed GNNs trained with L1 loss on accuracy in percentage points."""

    def __init__(self, params, pool, seeds=GNN_SEEDS):
        import torch
        torch.set_num_threads(3)
        self.torch, self.params, self.pool, self.seeds = torch, params, pool, seeds

    def collate(self, arrays):
        torch = self.torch
        xs, srcs, dsts, batch, outs, stats, offset = [], [], [], [], [], [], 0
        for i, (x, src, dst, out, stat) in enumerate(arrays):
            xs.append(x)
            srcs.append(src + offset)
            dsts.append(dst + offset)
            batch.append(np.full(len(x), i))
            outs.append(out + offset)
            stats.append(stat)
            offset += len(x)
        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(srcs)).long(),
                torch.from_numpy(np.concatenate(dsts)).long(), torch.from_numpy(np.concatenate(batch)).long(),
                torch.tensor(outs).long(), torch.from_numpy(np.stack(stats)))

    def fit(self, graphs, y):
        torch, p = self.torch, self.params
        from torch import nn
        arrays = [graph_arrays(g, self.pool) for g in graphs]
        target = torch.tensor(np.asarray(y) * 100, dtype=torch.float32)
        f_in, g_in = arrays[0][0].shape[1], arrays[0][4].shape[0]
        self.models = []
        for seed in self.seeds:
            torch.manual_seed(SEED + seed)
            rng = np.random.default_rng(SEED + seed)
            model = gnn_module(torch, nn)(f_in, g_in, p["hidden"], p["layers"], p["dropout"], float(target.mean()))
            optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=1e-4)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, p["epochs"])
            for _ in range(p["epochs"]):
                model.train()
                for chunk in np.array_split(rng.permutation(len(arrays)), max(1, len(arrays) // 64)):
                    optimizer.zero_grad()
                    loss = torch.nn.functional.l1_loss(model(*self.collate([arrays[i] for i in chunk])), target[chunk])
                    loss.backward()
                    optimizer.step()
                schedule.step()
            model.eval()
            self.models.append(model)
        return self

    def save(self, path):
        self.torch.save(dict(params=self.params, pool=self.pool, seeds=self.seeds,
                             states=[m.state_dict() for m in self.models]), path)

    @classmethod
    def load(cls, path):
        import torch
        from torch import nn
        bundle = torch.load(path, weights_only=False)
        network = cls(bundle["params"], bundle["pool"], bundle["seeds"])
        f_in, g_in = len(bundle["pool"]) + len(ROLES) + 5, 4
        network.models = []
        for state in bundle["states"]:
            model = gnn_module(torch, nn)(f_in, g_in, bundle["params"]["hidden"], bundle["params"]["layers"],
                                          bundle["params"]["dropout"], 0.)
            model.load_state_dict(state)
            model.eval()
            network.models.append(model)
        return network

    def predict(self, graphs):
        torch = self.torch
        arrays = [graph_arrays(g, self.pool) for g in graphs]
        with torch.no_grad():
            batches = [self.collate(arrays[i:i + 512]) for i in range(0, len(arrays), 512)]
            runs = [torch.cat([m(*b) for b in batches]).numpy() for m in self.models]
        return np.clip(np.mean(runs, axis=0) / 100, 0, 1)


# --------------------------------------------------------------- evaluation

def fold_errors(name, params, train, y, pool, a, b):
    """Absolute validation errors (percentage points) for one setting on one training fold."""
    if name == GNN:
        pred = GraphNetwork(params, pool).fit([train[i] for i in a], y[a]).predict([train[i] for i in b])
    else:
        x = encode(train, "Extra Trees", {}, pool)
        pred = fit_tree(name, params, [x[i] for i in a], y[a]).predict([x[i] for i in b]).clip(0, 1)
    return abs(pred - y[b]) * 100


def cross_validate(name, grid, train, y, pool, log, jobs):
    from joblib import Parallel, delayed
    splits = structure_folds(train)
    start = time.time()
    # Each (setting, fold) job has its own seed, so the number of parallel jobs does not change the results.
    losses = Parallel(n_jobs=jobs)(delayed(fold_errors)(name, params, train, y, pool, a, b)
                                   for params in grid for a, b in splits)
    rows = []
    for i, params in enumerate(grid):
        rows.append(dict(model=name, params=json.dumps(params),
                         cv_mae_pp=float(np.mean(np.concatenate(losses[i * len(splits):(i + 1) * len(splits)])))))
        log(f"{name:32s} {json.dumps(params):70s} CV MAE {rows[-1]['cv_mae_pp']:.3f}")
    log(f"{name}: {len(grid)} settings x {len(splits)} folds in {time.time()-start:.0f}s")
    return rows


def paired(errors, reference, graphs, rng):
    grouped = {}
    for g in graphs:
        grouped.setdefault(g["shape"], []).append(errors[g["id"]] - reference[g["id"]])
    blocks = np.array([np.mean(v) for _, v in sorted(grouped.items())])
    gain = blocks.mean()
    interval = np.quantile(rng.choice(blocks, (DRAWS, len(blocks))).mean(axis=1), [.025, .975])
    null = (rng.choice([-1, 1], (DRAWS, len(blocks))) * blocks).mean(axis=1)
    p = (1 + np.count_nonzero(abs(null) >= abs(gain) - 1e-12)) / (1 + DRAWS)
    return gain, interval, p


def tree_predictions():
    """Saved Extra Trees forecasts for the familiar-family test and the unseen families."""
    forecast = {}
    with (OUT / "predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["panel"] == "dev" and r["model"] == "Extra Trees":
                forecast[r["graph"]] = float(r["predicted_pct"]) / 100
    with (OUT / "family-holdout-predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            forecast[r["graph"]] = float(r["predicted_pct"]) / 100
    return forecast


def load_graphs():
    return [json.loads(line) for line in (DATA / "dataset.jsonl").read_text().splitlines()]


def holm(rows):
    previous = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        previous = max(previous, min(1., (len(rows) - i) * row["p"]))
        row["holm_p"] = previous
    return rows


def competitor_errors(graphs):
    """Absolute errors (pp) of every other model on the familiar-family test graphs."""
    from regressor_review import lookup_control
    errors = {name: {} for name in COMPETITORS}
    with (OUT / "predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["panel"] == "dev" and r["model"] in errors:
                errors[r["model"]][r["graph"]] = abs(float(r["predicted_pct"]) - float(r["measured_pct"]))
    errors["Assignment lookup"] = dict(lookup_control(graphs))
    return errors


def study(jobs=1, log=print):
    import joblib
    graphs = load_graphs()
    train = [g for g in graphs if g["split"] == "train"]
    held = [g for g in graphs if g["split"] in ("test", "family-holdout")]
    pool = joblib.load(OUT / "predictor.joblib")["pool"]
    y = np.array([g["measurements"]["dev"]["accuracy"] for g in train])

    validation, chosen, forecasts = [], {}, {"Extra Trees": tree_predictions()}
    for name, grid in [(GNN, GNN_GRID), *TREE_GRID.items()]:
        rows = cross_validate(name, grid, train, y, pool, log, jobs)
        validation.extend(rows)
        best = min(rows, key=lambda r: r["cv_mae_pp"])
        chosen[name] = best
        params = json.loads(best["params"])
        if name == GNN:
            network = GraphNetwork(params, pool).fit(train, y)
            network.save(OUT / "gnn-predictor.pt")
            pred = network.predict(held)
        else:
            x = encode(train, "Extra Trees", {}, pool)
            pred = fit_tree(name, params, x, y).predict(encode(held, "Extra Trees", {}, pool)).clip(0, 1)
        forecasts[name] = {g["id"]: float(p) for g, p in zip(held, pred)}
        log(f"best {name}: {best['params']} (CV {best['cv_mae_pp']:.3f})")
    write_csv(OUT / "gnn-validation.csv", validation)

    # One selection over every candidate: the tabular models' validation scores come from accuracy_model.py.
    candidates = {k: dict(params=v["params"], cv_mae_pp=v["cv_mae_pp"])
                  for k, v in json.loads((OUT / "selection.json").read_text())["choices"].items()}
    candidates[GNN] = dict(params=chosen[GNN]["params"], cv_mae_pp=chosen[GNN]["cv_mae_pp"])
    selected = min(candidates, key=lambda k: candidates[k]["cv_mae_pp"])
    sensitivity = {k: dict(params=chosen[k]["params"], cv_mae_pp=chosen[k]["cv_mae_pp"]) for k in TREE_GRID}
    (OUT / "model-selection.json").write_text(json.dumps(dict(selected=selected, candidates=candidates,
                                                              wide_grid_sensitivity=sensitivity), indent=2) + "\n")
    log(f"selected by validation MAE: {selected}")

    truth = {g["id"]: g["measurements"]["dev"]["accuracy"] for g in held}
    errors, summary, records = {}, [], []
    for name, forecast in forecasts.items():
        errors[name] = {gid: abs(forecast[gid] - truth[gid]) * 100 for gid in truth}
        for split in ("test", "family-holdout"):
            for cohort in ("all", *COHORTS):
                rows = [g for g in held if g["split"] == split and cohort in ("all", g["placement"])]
                p = np.array([forecast[g["id"]] for g in rows])
                t = np.array([truth[g["id"]] for g in rows])
                summary.append(dict(split=split, placement=cohort, model=name, graphs=len(rows), **score(p, t)))
        records.extend(dict(graph=g["id"], split=g["split"], placement=g["placement"], model=name,
                            predicted_pct=100 * forecast[g["id"]], measured_pct=100 * truth[g["id"]]) for g in held)
    write_csv(OUT / "gnn-errors.csv", summary)
    write_csv(OUT / "gnn-predictions.csv", records)
    comparisons(graphs, errors[GNN], errors["Extra Trees"])
    family_errors(graphs, errors[GNN])
    transfer(graphs, forecasts[GNN])
    for row in summary:
        if row["placement"] in ("all", "mixed"):
            log(f"{row['split']:15s} {row['placement']:6s} {row['model']:30s} MAE {row['mae_pp']:.2f}  R2 {row['r2']:.2f}")


def comparisons(graphs, gnn, trees):
    """Paired structure-level tests of the network against every other model, in one Holm family.

    Gains are the competitor's error minus the network's error, so positive values favour the network.
    """
    rng = np.random.default_rng(SEED)
    competitors = competitor_errors(graphs)
    tests = []
    for split, names in (("test", COMPETITORS), ("family-holdout", ("Extra Trees",))):
        for cohort in ("all", "mixed"):
            rows = [g for g in graphs if g["split"] == split and cohort in ("all", g["placement"])]
            for name in names:
                errors = competitors[name] if split == "test" else trees
                gain, (low, high), p = paired(errors, gnn, rows, rng)
                tests.append(dict(split=split, cohort=cohort, model=name, gain_pp=gain, low=low, high=high, p=p))
    write_csv(OUT / "gnn-paired.csv", holm(tests))


def family_errors(graphs, gnn):
    rows = []
    for split in ("test", "family-holdout"):
        for family in sorted({g["family"] for g in graphs if g["split"] == split}):
            members = [g for g in graphs if g["split"] == split and g["family"] == family]
            mixed = [g for g in members if g["placement"] == "mixed"]
            rows.append(dict(split=split, family=family, n=len(members), n_mixed=len(mixed),
                             mae_all=float(np.mean([gnn[g["id"]] for g in members])),
                             mae_mixed=float(np.mean([gnn[g["id"]] for g in mixed]))))
    write_csv(OUT / "gnn-family-errors.csv", rows)


def transfer(graphs, forecast):
    """Compare the network with a short direct run on the 448-question transfer set (as regressor_review.py does)."""
    from itertools import combinations
    from scipy.stats import rankdata
    rows = []
    for g in graphs:
        if "main" not in g["measurements"]:
            continue
        dev, main = (100 * g["measurements"][p]["accuracy"] for p in ("dev", "main"))
        yhat = 100 * forecast[g["id"]]
        rows.append(dict(graph=g["id"], shape=g["shape"], placement=g["placement"], dev=dev, main=main,
                         prediction=yhat, dev_gap=abs(dev - main), model_gap=abs(yhat - main)))
    write_csv(OUT / "gnn-transfer.csv", rows)
    groups = {"all": rows, "mixed": [r for r in rows if r["placement"] == "mixed"]}
    summary = {}
    for name, subset in groups.items():
        summary[name] = {k: float(np.mean([r[k] for r in subset])) for k in ("dev_gap", "model_gap")}
        summary[name]["n"] = len(subset)
    subset = groups["mixed"]
    x, y = [rankdata(np.round([r[k] for r in subset], 10)) for k in ("prediction", "main")]
    x -= x.mean()
    y -= y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    rho = x @ y / norm
    rng = np.random.default_rng(SEED)
    shuffled = rng.permuted(np.tile(y, (DRAWS, 1)), axis=1)
    p = (1 + np.count_nonzero(abs(shuffled @ x / norm) >= abs(rho) - 1e-12)) / (1 + DRAWS)
    summary["rank"] = dict(rho=float(rho), permutation_p=float(p))
    shortlist = sorted(subset, key=lambda r: -r["prediction"])[:3]
    random_best = [max(r["main"] for r in triple) for triple in combinations(subset, 3)]
    summary["top3"] = dict(first_choice=shortlist[0]["main"], random_triples=len(random_best),
                           mean_random_best=float(np.mean(random_best)), best=max(r["main"] for r in shortlist),
                           best_graph=max(shortlist, key=lambda r: r["main"])["graph"],
                           oracle=max(r["main"] for r in subset))
    (OUT / "gnn-transfer.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _one_seed(params, pool, train, y, held, seed):
    return GraphNetwork(params, pool, seeds=(seed,)).fit(train, y).predict(held)


def seed_check(jobs=1, seeds=tuple(range(3, 12))):
    """Refit the selected network with other random seeds to show how much its test error depends on the seed."""
    import joblib
    from joblib import Parallel, delayed
    graphs = load_graphs()
    train = [g for g in graphs if g["split"] == "train"]
    held = [g for g in graphs if g["split"] in ("test", "family-holdout")]
    y = np.array([g["measurements"]["dev"]["accuracy"] for g in train])
    pool = joblib.load(OUT / "predictor.joblib")["pool"]
    params = json.loads(json.loads((OUT / "model-selection.json").read_text())["candidates"][GNN]["params"])
    runs = Parallel(n_jobs=jobs)(delayed(_one_seed)(params, pool, train, y, held, s) for s in seeds)
    truth = np.array([g["measurements"]["dev"]["accuracy"] for g in held])
    groups = [(f"seed {s}", "single", [i]) for i, s in enumerate(seeds)]
    groups += [(f"seeds {seeds[i]}-{seeds[i + 2]}", "ensemble of 3", [i, i + 1, i + 2])
               for i in range(0, len(seeds) - 2, 3)]
    rows = []
    for label, kind, idx in groups:
        pred = np.mean([runs[i] for i in idx], axis=0)
        row = dict(run=label, kind=kind)
        for split in ("test", "family-holdout"):
            for cohort in ("all", "mixed"):
                mask = np.array([g["split"] == split and cohort in ("all", g["placement"]) for g in held])
                row[f"{split}_{cohort}_mae_pp"] = float(np.mean(np.abs(pred[mask] - truth[mask])) * 100)
        rows.append(row)
    write_csv(OUT / "gnn-seeds.csv", rows)
    return rows


def estimate(graph):
    """Predicted development accuracy of a graph from the saved graph neural network."""
    from placements import execution_graph
    from predict import features
    network = GraphNetwork.load(OUT / "gnn-predictor.pt")
    graph = execution_graph(graph)
    features(graph, "mean", network.pool)  # Validate the graph before prediction.
    roles = {n["id"]: n.get("role") for n in graph["nodes"]}
    if not all(roles.values()):
        dag = nx.DiGraph(graph["edges"])
        dag.add_nodes_from(roles)
        for n in graph["nodes"]:
            n["role"] = "decide" if n["id"] == graph["output"] else "review" if dag.in_degree(n["id"]) else "propose"
    return float(network.predict([graph])[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel jobs; changes speed, not results")
    parser.add_argument("--seeds", action="store_true", help="refit the selected network with nine other seeds")
    args = parser.parse_args()
    if args.seeds:
        for row in seed_check(args.jobs):
            print(row)
    else:
        study(args.jobs, lambda message: print(message, flush=True))
