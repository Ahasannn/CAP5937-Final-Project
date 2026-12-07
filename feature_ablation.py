"""Hold the Extra Trees estimator fixed and vary which parts of a graph it can see."""
import json

import numpy as np

from accuracy_model import DATA, OUT, features, fit_model, predict
from predict import write_csv


def run():
    graphs = [json.loads(line) for line in (DATA/"dataset.jsonl").read_text().splitlines()]
    train = [g for g in graphs if g["split"]=="train"]
    test = [g for g in graphs if g["split"]=="test"]
    pool = sorted({n["model"] for g in train for n in g["nodes"]})
    train_y = np.asarray([g["measurements"]["dev"]["accuracy"] for g in train])
    truth = np.asarray([g["measurements"]["dev"]["accuracy"] for g in test])
    config = json.loads((OUT/"selection.json").read_text())["choices"]["Extra Trees"]
    params = json.loads(config["params"])
    views = {
        "Checkpoint counts and final": lambda k: k.startswith(("count=","final=")),
        "Counts, final and wiring statistics": lambda k: not k.startswith(("root=","adviser=","link=")),
        "Plus root and final-adviser identities": lambda k: not k.startswith("link="),
        "Full graph including directed checkpoint pairs": lambda k: True,
    }
    def matrix(rows):
        return [features(g,"full",pool) for g in rows]
    train_x, test_x = matrix(train), matrix(test)
    results=[]
    for view, keep in views.items():
        def select(rows):
            return [{k:v for k,v in row.items() if keep(k)} for row in rows]
        model = fit_model("Extra Trees",params,select(train_x),train_y)
        error = abs(predict(model,select(test_x))-truth)*100
        for cohort in ("all","uniform","small","mixed","committee"):
            mask = np.array([cohort=="all" or g["placement"]==cohort for g in test])
            results.append(dict(view=view,cohort=cohort,graphs=int(mask.sum()),mae_pp=float(error[mask].mean())))
    write_csv(OUT/"graph-input-ablation.csv",results)


if __name__=="__main__":
    run()
