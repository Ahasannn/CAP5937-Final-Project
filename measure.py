"""Run the collaboration graphs on the question sets with the pinned LLMs, or audit a recorded run."""
import argparse
import fcntl
import hashlib
import json
import sqlite3

from collect import digest, execute, settings
from literature_families import DEV_BATCHES
from graph_utils import read_jsonl
from design import ROOT
from grading import QUESTIONS, QUESTION_FILES
from model_pool import POOL, RotatingInference

DATA = ROOT / "data/collab-graphs"
# Question file and its SHA-256 for each question set.
SPLITS = {
    "dev": (QUESTION_FILES["dev"], "06eba0edc4af0a4db7d3e1b48a2fe4711848e0d0ce7bab21d048b00b2bdbfa6e"),
    "main": (QUESTION_FILES["main"], "5ebb98610527d94bc636f4ccd4147c23c3c28dcc250f0c6b684d9693e0a65659"),
}


EXTRA = ("uniform", "committee")


class PanelInference(RotatingInference):
    """Reuse exact checkpoint and prompt matches from the verified response cache."""
    def generate(self, model, requests):
        keys = [(digest(model + "\0" + p),) for p in requests]
        self.db.executemany("insert or ignore into replies select * from cache.replies where key=?", keys)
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
    return ROOT / "results/runs" / panel


def workload_for(panel):
    return "main" if panel in ("main", "main-placement") else "dev"


def inputs(panel):
    filename = "extra-graphs.jsonl" if panel in EXTRA else "core-graphs.jsonl"
    if panel in ("main-placement", *DEV_BATCHES):
        filename="graphs.jsonl"
    graphs = read_jsonl(DATA / filename)
    if panel in DEV_BATCHES:
        graphs = [g for g in graphs if g["family"] in DEV_BATCHES[panel]]
    if panel in EXTRA:
        graphs = [g for g in graphs if g["placement"]==panel]
    if panel=="main-placement":
        graphs=[g for g in graphs if g["shape"]=="fresh-fork-join-01" and g["placement"]!="mixed"]
        assert len(graphs)==11
    name, checksum = SPLITS[workload_for(panel)]
    raw = (QUESTIONS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"{name} does not match the question set used for the measurements")
    if panel == "main":
        # Select a held-out mixed placement in each family before reading performance labels.
        candidates = [g for g in graphs if g["split"] == "test" and g["id"].endswith("-mixed")]
        graphs = [min((g for g in candidates if g["family"] == family), key=lambda g: g["id"])
                  for family in sorted({g["family"] for g in graphs})]
    return graphs, json.loads(raw)


def run(panel):
    from trace_audit import audit
    graphs, items = inputs(panel)
    folder = panel_dir(panel)
    folder.mkdir(parents=True, exist_ok=True)
    source_panel = workload_for(panel)
    hardware = settings()
    meta = hardware | dict(models=POOL, graphs_sha256=digest(json.dumps(graphs, sort_keys=True)),
                           items_sha256=digest(json.dumps(items, sort_keys=True)),
                           workload_sha256=SPLITS[source_panel][1],
                           collector_sha256=digest((ROOT / "collect.py").read_text()),
                           grader_file_sha256=hashlib.sha256((ROOT / "grading.py").read_bytes()).hexdigest())
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = folder / "settings.json"
        if config.exists() and json.loads(config.read_text()) != meta:
            raise ValueError("Existing cache has a different graph set, workload or inference settings")
        config.write_text(json.dumps(meta, indent=2) + "\n")
        seed = folder / "source.sqlite"
        with sqlite3.connect(seed.as_uri(), uri=True) as db:
            db.execute("create table if not exists replies (key text primary key, model text, prompt text, text text, input_tokens integer, output_tokens integer)")
            # Runs on the same questions share identical (checkpoint, prompt) calls.
            sources = ("dev",) if panel in EXTRA else ()
            if panel in DEV_BATCHES:
                sources += ("dev", "committee", "uniform")
            if panel == "main-placement":
                sources += ("main",)
            for name in sources:
                prior = panel_dir(name)
                if not (prior / "calls.sqlite").exists():
                    continue  # Responses missing from the cache are generated on the GPU.
                info = json.loads((prior / "settings.json").read_text())
                if any(hardware[k] != info[k] for k in hardware if k != "models") or info["items_sha256"] != meta["items_sha256"]:
                    raise ValueError(f"Incompatible source {name}")
                if info["collector_sha256"] != meta["collector_sha256"]:
                    raise ValueError(f"Incompatible collector at {name}")
                db.execute("attach database ? as prior", (f"file:{prior/'calls.sqlite'}?mode=ro",))
                db.execute("insert or ignore into replies select * from prior.replies")
                db.commit()
                db.execute("detach database prior")
        runner = PanelInference(folder / "calls.sqlite", seed)
        execute(graphs, items, runner, folder, panel)
        runner.db.close()
        _, counts = audit(panel, graphs, items)
        (folder / "audit.json").write_text(json.dumps(counts, indent=2) + "\n")
        print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=(*SPLITS,*EXTRA,"main-placement",*DEV_BATCHES))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        from trace_audit import audit
        print(audit(args.panel, *inputs(args.panel))[1])
    else:
        run(args.panel)
