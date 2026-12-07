"""Paired tests, transfer panels, family errors and mixed-row weighting for the regressors fitted by accuracy_model.py."""
import csv
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from accuracy_model import DATA, OUT, SEED, encode, fit_model, predict, score, structure_folds
from predict import write_csv

DRAWS = 20000


def read_csv(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def matched_tests(losses, graphs, selected):
    rng = np.random.default_rng(SEED)
    results = []
    for cohort in ("all", "mixed"):
        rows = [g for g in graphs if g["split"] == "test" and
                (cohort == "all" or g["placement"] == cohort)]
        for model, error in losses.items():
            if model == selected:
                continue
            grouped = defaultdict(list)
            for g in rows:
                gid = g["id"]
                grouped[g["shape"]].append(error[gid] - losses[selected][gid])
            blocks = np.array([np.mean(grouped[k]) for k in sorted(grouped)])
            gain = blocks.mean()
            interval = np.quantile(rng.choice(blocks, (DRAWS, len(blocks))).mean(axis=1), [.025, .975])
            null = (rng.choice([-1, 1], (DRAWS, len(blocks))) * blocks).mean(axis=1)
            p = (1 + np.count_nonzero(abs(null) >= abs(gain) - 1e-12)) / (1 + DRAWS)
            results.append(dict(cohort=cohort, model=model, gain_pp=gain, low=interval[0],
                                high=interval[1], p=p, holm_p=None))
    previous = 0
    for i, row in enumerate(sorted(results, key=lambda r: r["p"])):
        previous = max(previous, min(1., (len(results) - i) * row["p"]))
        row["holm_p"] = previous
    write_csv(OUT / "regressor-paired.csv", results)


def panel_transfer(graphs, forecasts):
    rows = []
    for g in graphs:
        if "main" not in g["measurements"]:
            continue
        dev, main = (100*g["measurements"][p]["accuracy"] for p in ("dev", "main"))
        yhat = forecasts[g["id"]]
        rows.append(dict(graph=g["id"], shape=g["shape"], placement=g["placement"], dev=dev,
                         main=main, prediction=yhat, dev_gap=abs(dev-main), model_gap=abs(yhat-main)))
    write_csv(OUT / "matched-panels.csv", rows)
    groups = {"all": rows, "mixed": [r for r in rows if r["placement"] == "mixed"]}
    summary = {}
    for name, subset in groups.items():
        summary[name] = {k: float(np.mean([r[k] for r in subset])) for k in ("dev_gap", "model_gap")}
        summary[name]["n"] = len(subset)
    subset = groups["mixed"]
    x, y = [rankdata(np.round([r[k] for r in subset], 10)) for k in ("prediction", "main")]
    x -= x.mean()
    y -= y.mean()
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    rho = x @ y / norm
    rng = np.random.default_rng(SEED)
    shuffled = rng.permuted(np.tile(y, (DRAWS, 1)), axis=1)
    p = (1 + np.count_nonzero(abs(shuffled @ x / norm) >= abs(rho)-1e-12)) / (1 + DRAWS)
    summary["rank"] = dict(rho=rho, permutation_p=p)
    shortlist = sorted(subset, key=lambda r: -r["prediction"])[:3]
    random_best = [max(r["main"] for r in triple) for triple in combinations(subset, 3)]
    summary["top3"] = dict(first_choice=shortlist[0]["main"], random_triples=len(random_best),
                           mean_random_best=float(np.mean(random_best)), best=max(r["main"] for r in shortlist),
                           oracle=max(r["main"] for r in subset),
                           hits=len({r["graph"] for r in shortlist} &
                                    {r["graph"] for r in sorted(subset, key=lambda r: -r["main"])[:3]}))
    (OUT / "panel-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def weighted_search(graphs):
    train = [g for g in graphs if g["split"] == "train"]
    test = [g for g in graphs if g["split"] == "test"]
    pool = sorted({n["model"] for g in train for n in g["nodes"]})
    params = json.loads(json.loads((OUT / "selection.json").read_text())["choices"]["Extra Trees"]["params"])
    x = encode(train, "Extra Trees", params, pool)
    y = np.array([g["measurements"]["dev"]["accuracy"] for g in train])
    mixed = np.array([g["placement"] == "mixed" for g in train])
    folds = structure_folds(train)
    results = []
    for trees in (80, 160, 320):
        for weight in (1, 4, 11):
            weights = np.where(mixed, weight, 1)
            predictions = np.empty(len(y))
            for a, b in folds:
                model = fit_model("Extra Trees", params | dict(trees=trees), [x[i] for i in a],
                                  y[a], weights[a])
                predictions[b] = predict(model, [x[i] for i in b])
            error = abs(predictions - y)*100
            results.append(dict(trees=trees, mixed_weight=weight, cv_all=error.mean(),
                                cv_mixed=error[mixed].mean(), test_all=None, test_mixed=None))
    best = min(results, key=lambda r: r["cv_mixed"])
    model = fit_model("Extra Trees", params | dict(trees=best["trees"]), x, y,
                      np.where(mixed, best["mixed_weight"], 1))
    error = abs(predict(model, encode(test, "Extra Trees", params, pool)) -
                np.array([g["measurements"]["dev"]["accuracy"] for g in test])) * 100
    best["test_all"] = error.mean()
    best["test_mixed"] = error[[g["placement"] == "mixed" for g in test]].mean()
    write_csv(OUT / "mixed-weight-search.csv", results)


def lookup_control(graphs):
    """An MAE-oriented identity baseline fitted only to training labels."""
    def key(g):
        output = next(n["model"] for n in g["nodes"] if n["id"] == g["output"])
        return g["placement"], output

    groups = defaultdict(list)
    for g in graphs:
        if g["split"] == "train":
            groups[key(g)].append(g["measurements"]["dev"]["accuracy"])
    medians = {k: np.median(v) for k, v in groups.items()}
    rows = [g for g in graphs if g["split"] == "test"]
    estimates = np.array([medians[key(g)] for g in rows])
    truth = np.array([g["measurements"]["dev"]["accuracy"] for g in rows])
    records = []
    for group in ("all", "uniform", "small", "mixed", "committee"):
        mask = [group == "all" or g["placement"] == group for g in rows]
        records.append(dict(placement=group, model="Assignment lookup", graphs=sum(mask),
                            **score(estimates[mask], truth[mask])))
    write_csv(OUT / "assignment-lookup.csv", records)
    return {g["id"]: e for g, e in zip(rows, abs(estimates - truth)*100)}


def main():
    graphs = [json.loads(line) for line in (DATA / "dataset.jsonl").read_text().splitlines()]
    selected = json.loads((OUT / "selection.json").read_text())["selected"]
    losses = defaultdict(dict)
    forecasts = {}
    for r in read_csv("predictions.csv"):
        if r["panel"] == "dev":
            yhat = float(r["predicted_pct"])
            losses[r["model"]][r["graph"]] = abs(yhat - float(r["measured_pct"]))
            if r["model"] == selected:
                forecasts[r["graph"]] = yhat
    losses["Assignment lookup"] = lookup_control(graphs)
    matched_tests(losses, graphs, selected)
    panel_transfer(graphs, forecasts)
    errors = losses[selected].copy()
    for r in read_csv("family-holdout-predictions.csv"):
        errors[r["graph"]] = abs(float(r["predicted_pct"]) - float(r["measured_pct"]))
    families = defaultdict(list)
    for g in graphs:
        if g["id"] in errors:
            families[g["split"], g["family"]].append(g)
    records = []
    for (split, family), rows in sorted(families.items()):
        mixed = [g for g in rows if g["placement"] == "mixed"]
        records.append(dict(split=split, family=family, n=len(rows), n_mixed=len(mixed),
                            mae_all=np.mean([errors[g["id"]] for g in rows]),
                            mae_mixed=np.mean([errors[g["id"]] for g in mixed])))
    write_csv(OUT / "family-assignment-errors.csv", records)
    weighted_search(graphs)


if __name__ == "__main__":
    main()
