"""Measure seeded mixed-size node assignments on the same workloads as the first run."""
import argparse
import fcntl
import gc
import json
import random
import sqlite3
from pathlib import Path

from collect import ARENA, Inference, digest, execute, read_graphs, settings
from design import MODELS, ROOT

LARGER = [
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
    "allenai/OLMoE-1B-7B-0924-Instruct@7f1c97f440f06ce36705e4f2b843edb5925f4498",
    "unsloth/Meta-Llama-3.1-8B-Instruct@a2856192dd7c25b842431f39c179a6c2c2f627d1",
]
POOL = MODELS + LARGER

def assignments(seed=593711):
    rng = random.Random(seed)
    rows = []
    for split in ("train", "test"):
        shapes = [r for r in read_graphs() if r["split"] == split and r["id"].endswith("-a")]
        finals = (POOL * (len(shapes)//len(POOL) + 1))[:len(shapes)]
        rng.shuffle(finals)
        for shape, final in zip(shapes, finals):
            while True:
                placement = [rng.choice(POOL) for _ in shape["nodes"][:-1]] + [final]
                if any(m in LARGER for m in placement):
                    break
            nodes = [n | {"model": m} for n,m in zip(shape["nodes"], placement)]
            rows.append(shape | {"id": shape["shape"]+"-mixed", "nodes": nodes})
    return rows

def items_for(panel):
    path = (ARENA/"benchmarks/composition-main/composition-main-dev-r2.json" if panel == "dev"
            else ROOT/"data/field-questions.json")
    return json.loads(path.read_text())

class RotatingInference(Inference):
    """Keep just the active checkpoint on the GPU and reuse matching original calls."""
    def __init__(self, path, source_path):
        self.db = sqlite3.connect(path.as_uri(), uri=True)
        with sqlite3.connect(f"file:{source_path}?mode=ro",uri=True) as source:
            schema = source.execute("select sql from sqlite_master where name='replies'").fetchone()[0]
        if not self.db.execute("select 1 from sqlite_master where name='replies'").fetchone():
            self.db.execute(schema)
        self.db.execute("attach database ? as original", (f"file:{source_path}?mode=ro",))
        self.pool = {}

    def generate(self, model, requests):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        keys = [(digest(model+"\0"+p),) for p in requests]
        if model in MODELS:
            self.db.executemany("insert or ignore into replies select * from original.replies where key=?", keys)
            self.db.commit()
        if model not in self.pool:
            self.pool.clear()
            gc.collect()
            torch.cuda.empty_cache()
            repo,rev = model.split("@")
            tok = AutoTokenizer.from_pretrained(repo,revision=rev,padding_side="left")
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            net = AutoModelForCausalLM.from_pretrained(repo,revision=rev,dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to("cuda").eval()
            self.pool[model] = tok,net
        return super().generate(model,requests)

def run(panel):
    name = "mixed-"+panel
    directory = ROOT/"results"/name
    directory.mkdir(exist_ok=True)
    rows = assignments()
    if panel == "field":
        rows = [r for r in rows if r["split"] == "test"]
    items = items_for(panel)
    previous = ROOT/"results"/panel
    config = settings()
    source = json.loads((previous/"settings.json").read_text())
    if any(source[k] != v for k,v in config.items()) or source["items_sha256"] != digest(json.dumps(items,sort_keys=True)):
        raise ValueError("Original call cache settings or questions differ.")
    config.update(models=POOL,seed=593711,panel=name,items_sha256=source["items_sha256"],
                  graphs_sha256=digest(json.dumps(rows,sort_keys=True)),collector_sha256=source["collector_sha256"],
                  mixed_runner_sha256=digest(Path(__file__).read_text()))
    with (directory/".lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory/"settings.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Output belongs to different inputs or settings.")
        path.write_text(json.dumps(config,indent=2)+"\n")
        runner = RotatingInference(directory/"calls.sqlite",previous/"calls.sqlite")
        execute(rows,items,runner,directory,name)
        from assemble import audit
        _, counts = audit(name,rows,items)
        (directory/"audit.json").write_text(json.dumps(counts,indent=2)+"\n")
        print(counts,flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("design","dev","field"))
    action=parser.parse_args().action
    if action=="design":
        (ROOT/"data/mixed-topologies.jsonl").write_text("".join(json.dumps(r)+"\n" for r in assignments()))
    else:
        run(action)
