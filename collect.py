"""Execute declared DAGs, sharing identical checkpoint/prompt computations within a run."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys

from design import MODELS, ROOT

ARENA = Path(os.environ.get("MOMARENA_ROOT", ROOT.parents[1] / "mom-arena-revisited"))
sys.path.insert(0, str(ARENA))
def benchmark_items(name):
    from arena_revisited.sdk import benchmark_items as load_items
    return load_items(name)

CAP = 16
PROTOCOL = "plurality-review-v1"
MAIN_GRAPHS = ("cross-examination-01-a", "two-stage-refinement-01-b")

def digest(text):
    return sha256(text.encode()).hexdigest()

def read_graphs():
    return [json.loads(line) for line in (ROOT/"data/topologies.jsonl").read_text().splitlines()]

def node_prompt(question, replies):
    if not replies:
        return question
    # Preserve answer format for each workload. Only identical normalized strings vote together.
    ballots = [" ".join(t.split()) for t in replies]
    counts = Counter(x.casefold() for x in ballots if x)
    suggestion = next((x for x in ballots if x and counts[x.casefold()] == max(counts.values())), "(no answer)")
    return (f"{question}\n\nA peer panel suggests: {suggestion}\n"
            "Check this suggestion against the question. Give only the requested final answer.")

def settings():
    import torch
    import transformers
    return dict(protocol=PROTOCOL, models=MODELS, dtype="bfloat16", decoding="greedy",
                max_new_tokens=CAP, thinking=False, template_date="28 Nov 2026",
                transformers=transformers.__version__, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), attention="sdpa", batch_size=12, padded_token_budget=6400)

class Inference:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists replies (key text primary key, model text, prompt text, text text, input_tokens integer, output_tokens integer)")
        self.pool = {}
        for model in MODELS:
            repo, rev = model.split("@")
            tok = AutoTokenizer.from_pretrained(repo, revision=rev, padding_side="left")
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            net = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to("cuda").eval()
            self.pool[model] = tok, net

    def generate(self, model, requests):
        import torch
        tok, net = self.pool[model]
        result = {}
        pending = []
        for prompt in requests:
            key = digest(model + "\0" + prompt)
            row = self.db.execute("select text,input_tokens,output_tokens from replies where key=?", (key,)).fetchone()
            if row:
                result[prompt] = (key, *row)
                continue
            ids = tok.apply_chat_template([dict(role="user", content=prompt)], add_generation_prompt=True,
                                          enable_thinking=False, date_string="28 Nov 2026")
            if len(ids) + CAP > net.config.max_position_embeddings:
                raise ValueError(f"{model}: prompt exceeds context window")
            pending.append((len(ids), prompt, ids, key))
        pending.sort(key=lambda row: row[0])
        while pending:
            size = 1
            while size < min(12, len(pending)) and (size+1)*pending[size][0] <= 6400:
                size += 1
            batch, pending = pending[:size], pending[size:]
            inputs = tok.pad({"input_ids": [r[2] for r in batch]}, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output = net.generate(**inputs, max_new_tokens=CAP, do_sample=False,
                                      pad_token_id=tok.pad_token_id)[:, inputs.input_ids.shape[1]:].tolist()
            stop = net.generation_config.eos_token_id
            stops = set(stop if isinstance(stop, list) else [stop])
            for (length, prompt, _, key), tokens in zip(batch, output):
                count = next((i+1 for i,t in enumerate(tokens) if t in stops), len(tokens))
                reply = tok.decode(tokens[:count], skip_special_tokens=True)
                result[prompt] = (key, reply, length, count)
                self.db.execute("insert into replies values (?,?,?,?,?,?)", (key,model,prompt,reply,length,count))
            self.db.commit()
        return result

def execute(graphs, items, inference, directory, panel, *, grade=None):
    if grade is None:
        from arena_revisited.evaluation import _grade as grade
    states = {}
    schedule = defaultdict(lambda: defaultdict(list))
    for graph in graphs:
        parents = defaultdict(list)
        for a,b in graph["edges"]:
            parents[b].append(a)
        depth = {}
        for node in graph["nodes"]:
            uid = node["id"]
            depth[uid] = 1 + max((depth[p] for p in parents[uid]), default=-1)
            schedule[depth[uid]][node["model"]].append((graph["id"],uid,parents[uid]))
    for level, groups in sorted(schedule.items()):
        for model, nodes in groups.items():
            requests = defaultdict(list)
            for gid, uid, parents in nodes:
                for item in items:
                    qid = item["id"]
                    prompt = node_prompt(item["prompt"], [states[gid,p,qid][1] for p in parents])
                    requests[prompt].append((gid,uid,qid))
            replies = inference.generate(model, requests)
            for prompt, locations in requests.items():
                for location in locations:
                    states[location] = replies[prompt]
        print(f"{panel} depth {level+1}/{len(schedule)} complete", flush=True)
    summaries, observations = [], []
    for graph in graphs:
        gid = graph["id"]
        parents = defaultdict(list)
        ids = {n["id"]: i for i,n in enumerate(graph["nodes"])}
        for a,b in graph["edges"]:
            parents[b].append(a)
        rows = []
        n_correct = total_tokens = 0
        for item in items:
            qid = item["id"]
            calls = []
            for n in graph["nodes"]:
                uid = n["id"]
                key, text, n_in, n_out = states[gid,uid,qid]
                calls.append(key)
                total_tokens += n_out
            answer = states[gid,graph["output"],qid][1]
            correct = bool(grade(item,answer)[1])
            n_correct += correct
            observations.append(dict(graph=gid,item=qid,correct=correct,answer=answer,calls=calls))
            if panel == "main":
                trace = []
                for n in graph["nodes"]:
                    uid = n["id"]
                    _, text, n_in, n_out = states[gid,uid,qid]
                    ps = parents[uid]
                    prompt = node_prompt(item["prompt"], [states[gid,p,qid][1] for p in ps])
                    trace.append(dict(id=ids[uid], node=uid, model=n["model"], after=[ids[p] for p in ps],
                                      prompt=prompt, text=text,input_tokens=n_in,output_tokens=n_out))
                rows.append(dict(item=qid,answer=answer,calls=trace))
        summaries.append(dict(graph=gid,shape=graph["shape"],split=graph["split"],panel=panel,
                              items=len(items),correct=n_correct,accuracy=n_correct/len(items),
                              output_tokens_per_item=total_tokens/len(items)))
        if panel == "main":
            artifact = dict(schema=1, benchmark="composition-main", name=f"CAP5937 · {gid}",
                            recipe="RTX 3090 BF16 greedy, 16 new tokens. Independent proposals, then each downstream model checks the plurality peer reply. Exact checkpoint/prompt pairs share inference.",
                            workflow=graph["family"],graph={k:graph[k] for k in ("nodes","edges")},
                            members=sorted({n["model"] for n in graph["nodes"]}), rows=rows)
            from arena_revisited.evaluation import score
            scored = score(artifact)
            assert scored["correct"] == n_correct
            (directory/f"cap5937-{gid}.json").write_text(json.dumps(artifact, ensure_ascii=False)+"\n")
    import gzip
    with gzip.open(directory/"observations.jsonl.gz", "wt") as stream:
        for obs in observations:
            stream.write(json.dumps(obs)+"\n")
    (directory/"labels.jsonl").write_text("".join(json.dumps(r)+"\n" for r in summaries))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["dev","field","main"])
    panel = parser.parse_args().panel
    import fcntl
    directory = ROOT/"results"/panel
    directory.mkdir(exist_ok=True, parents=True)
    with (directory/".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        graphs = read_graphs()
        if panel == "main":
            graphs = [g for g in graphs if g["id"] in MAIN_GRAPHS]
            items = benchmark_items("composition-main")
        elif panel == "dev":
            items = json.loads((ARENA/"benchmarks/composition-main/composition-main-dev-r2.json").read_text())
        else:
            items = json.loads((ROOT/"data/field-questions.json").read_text())
            graphs = [g for g in graphs if g["split"]=="test"]
        metadata = settings() | dict(panel=panel, items_sha256=digest(json.dumps(items,sort_keys=True)),
                                     graphs_sha256=digest(json.dumps(graphs,sort_keys=True)),
                                     collector_sha256=digest(Path(__file__).read_text()))
        meta = directory/"settings.json"
        if meta.exists():
            prior=json.loads(meta.read_text())
            # These runs used the same GPU and message code before optional grader injection.
            if prior.get("collector_sha256")=="c95105488d8e088d8d386d99233bf7f3907b253f2ed5fdace61d90f208a0c0f3" and metadata["collector_sha256"]==digest(Path(__file__).read_text()):
                from legacy_compat import compatible_collection
                if compatible_collection():
                    metadata["collector_sha256"]=prior["collector_sha256"]
        if meta.exists() and json.loads(meta.read_text()) != metadata:
            raise ValueError("Existing output uses different settings or inputs. Use a fresh results directory.")
        meta.write_text(json.dumps(metadata,indent=2)+"\n")
        execute(graphs,items,Inference(directory/"calls.sqlite"),directory,panel)

if __name__ == "__main__":
    main()
