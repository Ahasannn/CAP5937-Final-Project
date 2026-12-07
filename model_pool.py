"""The eight-checkpoint model pool and a GPU runner that loads one checkpoint at a time."""
import gc
import sqlite3

from collect import Inference, digest
from design import MODELS

LARGER = [
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
    "allenai/OLMoE-1B-7B-0924-Instruct@7f1c97f440f06ce36705e4f2b843edb5925f4498",
    "unsloth/Meta-Llama-3.1-8B-Instruct@a2856192dd7c25b842431f39c179a6c2c2f627d1",
]
POOL = MODELS + LARGER

class RotatingInference(Inference):
    """Keep only the active checkpoint on the GPU and reuse matching cached calls."""
    def __init__(self, path, source_path):
        self.db = sqlite3.connect(path.as_uri(), uri=True)
        with sqlite3.connect(f"file:{source_path}?mode=ro",uri=True) as source:
            schema = source.execute("select sql from sqlite_master where name='replies'").fetchone()[0]
        if not self.db.execute("select 1 from sqlite_master where name='replies'").fetchone():
            self.db.execute(schema)
        self.db.execute("attach database ? as cache", (f"file:{source_path}?mode=ro",))
        self.pool = {}

    def generate(self, model, requests):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        keys = [(digest(model+"\0"+p),) for p in requests]
        if model in MODELS:
            self.db.executemany("insert or ignore into replies select * from cache.replies where key=?", keys)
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
