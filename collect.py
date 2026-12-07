"""Execute declared DAGs, sharing identical checkpoint/prompt computations within a run."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
import sqlite3

from design import MODELS
from grading import grade as grade_answer

CAP = 16
PROTOCOL = "plurality-review-v1"

def digest(text):
    return sha256(text.encode()).hexdigest()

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

def execute(graphs, items, inference, directory, panel, *, grade=grade_answer):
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
        summaries.append(dict(graph=gid,shape=graph["shape"],split=graph["split"],panel=panel,
                              items=len(items),correct=n_correct,accuracy=n_correct/len(items),
                              output_tokens_per_item=total_tokens/len(items)))
    with gzip.open(directory/"observations.jsonl.gz", "wt") as stream:
        for obs in observations:
            stream.write(json.dumps(obs)+"\n")
    (directory/"labels.jsonl").write_text("".join(json.dumps(r)+"\n" for r in summaries))
