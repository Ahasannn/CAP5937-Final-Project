"""Measure LLM-labelled collaboration graphs on MoMArena's compiled Composition Main."""
import argparse
import fcntl
import hashlib
import json
import sqlite3
from pathlib import Path

from collect import ARENA, digest, execute, settings
from arena_literature import DEV_BATCHES
from arena_graph_utils import read_jsonl
from design import ROOT
from legacy_compat import compatible_collection
from mixed import POOL, RotatingInference

DATA = ROOT / "data/arena-topology"
SPLITS = {
    "dev": ("benchmarks/composition-main/composition-main-dev-r2.json",
            "06eba0edc4af0a4db7d3e1b48a2fe4711848e0d0ce7bab21d048b00b2bdbfa6e", ("dev", "mixed-dev")),
    "main": ("arena_revisited/data/composition-main.json",
             "5ebb98610527d94bc636f4ccd4147c23c3c28dcc250f0c6b684d9693e0a65659",
             ("main", "mixed-main", "solos", "mixed-solos")),
}


EXTRA = ("uniform", "committee")
LEADERBOARD_PANELS = {
    "leaderboard-aggregation": (
        "layered-aggregation-06-mixed",
        "parallel-draft-revision-05-mixed",
        "cumulative-review-03-mixed",
    ),
    "leaderboard-branching": (
        "branching-proposal-tree-09-mixed",
        "feedback-revision-08-mixed",
    ),
}


class PanelInference(RotatingInference):
    """Reuse exact checkpoint and prompt matches from the verified MoMArena source cache."""
    def generate(self, model, requests):
        keys = [(digest(model + "\0" + p),) for p in requests]
        self.db.executemany("insert or ignore into replies select * from original.replies where key=?", keys)
        self.db.commit()
        found = {}
        missing = []
        for p, (key,) in zip(requests, keys):
            row = self.db.execute(
                "select text,input_tokens,output_tokens from replies where key=?", (key,)
            ).fetchone()
            if row is None:
                missing.append(p)
            else:
                found[p] = (key, *row)
        if missing:
            found.update(super().generate(model, missing))
        return found


def panel_dir(panel):
    return ROOT / "results" / f"arena-topology-{panel}"


def workload_for(panel):
    return "main" if panel in ("main", "main-placement", *LEADERBOARD_PANELS) else "dev"


def inputs(panel):
    filename = "extra-graphs.jsonl" if panel in EXTRA else "core-graphs.jsonl"
    if panel in ("main-placement", *LEADERBOARD_PANELS, *DEV_BATCHES):
        filename="graphs.jsonl"
    graphs = read_jsonl(DATA / filename)
    if panel in DEV_BATCHES:
        graphs = [g for g in graphs if g["family"] in DEV_BATCHES[panel]]
    if panel in EXTRA:
        graphs = [g for g in graphs if g["placement"]==panel]
    if panel=="main-placement":
        graphs=[g for g in graphs if g["shape"]=="fresh-fork-join-01" and g["placement"]!="mixed"]
        assert len(graphs)==11
    if panel in LEADERBOARD_PANELS:
        by_id = {g["id"]: g for g in graphs if g["split"] == "family-holdout"}
        graphs = [by_id[gid] for gid in LEADERBOARD_PANELS[panel]]
    relative, checksum, _ = SPLITS[workload_for(panel)]
    raw = (ARENA / relative).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Expected compiled MoMArena release at {relative}")
    if panel == "main":
        # Select a held-out mixed placement in each family before reading performance labels.
        candidates = [g for g in graphs if g["split"] == "test" and g["id"].endswith("-mixed")]
        graphs = [min((g for g in candidates if g["family"] == family), key=lambda g: g["id"])
                  for family in sorted({g["family"] for g in graphs})]
    return graphs, json.loads(raw)


def run(panel):
    from assemble import audit
    graphs, items = inputs(panel)
    folder = panel_dir(panel)
    folder.mkdir(parents=True, exist_ok=True)
    source_panel = workload_for(panel)
    hardware = settings()
    meta = hardware | dict(models=POOL, graphs_sha256=digest(json.dumps(graphs, sort_keys=True)),
                           items_sha256=digest(json.dumps(items, sort_keys=True)),
                           workload_sha256=SPLITS[source_panel][1],
                           collector_sha256=digest((ROOT / "collect.py").read_text()),
                           grader_file_sha256=hashlib.sha256((ARENA/"arena_revisited/evaluation.py").read_bytes()).hexdigest())
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = folder / "settings.json"
        if config.exists() and json.loads(config.read_text()) != meta:
            raise ValueError("Existing cache has a different graph set, workload or inference settings")
        config.write_text(json.dumps(meta, indent=2) + "\n")
        seed = folder / "source.sqlite"
        with sqlite3.connect(seed.as_uri(), uri=True) as db:
            db.execute("create table if not exists replies (key text primary key, model text, prompt text, text text, input_tokens integer, output_tokens integer)")
            sources=SPLITS[source_panel][2]+(("arena-topology-dev",) if panel in EXTRA else ())
            if panel in DEV_BATCHES:
                sources += ("arena-topology-dev", "arena-topology-committee", "arena-topology-uniform")
            if panel=="main-placement": sources+=("arena-topology-main",)
            if panel in LEADERBOARD_PANELS:
                sources += ("arena-topology-main", "arena-topology-main-placement", "arena-topology-leaderboard-main")
            for name in sources:
                prior = ROOT / "results" / name
                if not (prior / "calls.sqlite").exists():
                    continue  # Fresh reruns can generate every response on a GPU.
                info = json.loads((prior / "settings.json").read_text())
                if any(hardware[k] != info[k] for k in hardware if k != "models") or info["items_sha256"] != meta["items_sha256"]:
                    raise ValueError(f"Incompatible source {name}")
                if info.get("collector_sha256", meta["collector_sha256"]) not in {meta["collector_sha256"], "c95105488d8e088d8d386d99233bf7f3907b253f2ed5fdace61d90f208a0c0f3" if compatible_collection() else ""}:
                    raise ValueError(f"Incompatible collector at {name}")
                db.execute("attach database ? as prior", (f"file:{prior/'calls.sqlite'}?mode=ro",))
                db.execute("insert or ignore into replies select * from prior.replies")
                db.commit()
                db.execute("detach database prior")
        runner = PanelInference(folder / "calls.sqlite", seed)
        execute(graphs, items, runner, folder, folder.name)
        runner.db.close()
        _, counts = audit(folder.name, graphs, items)
        (folder / "audit.json").write_text(json.dumps(counts, indent=2) + "\n")
        print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=(*SPLITS,*EXTRA,"main-placement",*DEV_BATCHES,*LEADERBOARD_PANELS))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        from assemble import audit
        print(audit(panel_dir(args.panel).name, *inputs(args.panel))[1])
    else:
        run(args.panel)
