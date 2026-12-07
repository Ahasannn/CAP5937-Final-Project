"""Generate the graph inputs for the ML dataset independently of questions, replies or scores."""
import json
import random

from literature_families import FAMILIES as LITERATURE
from placements import add_placements, enrich
from graph_utils import graph_catalog, validate_shapes
from design import ROOT, generate
from model_pool import LARGER, POOL
from topology_families import additional_designs


def mixed_assignments(designs, seed=593711):
    """One seeded mixed-size assignment per base structure, with at least one larger checkpoint."""
    rng = random.Random(seed)
    rows = []
    for split in ("train", "test"):
        shapes = [r for r in designs if r["split"] == split and r["id"].endswith("-a")]
        finals = (POOL * (len(shapes)//len(POOL) + 1))[:len(shapes)]
        rng.shuffle(finals)
        for shape, final in zip(shapes, finals):
            while True:
                placement = [rng.choice(POOL) for _ in shape["nodes"][:-1]] + [final]
                if any(m in LARGER for m in placement):
                    break
            nodes = [n | {"model": m} for n, m in zip(shape["nodes"], placement)]
            rows.append(shape | {"id": shape["shape"]+"-mixed", "nodes": nodes})
    return rows


if __name__ == "__main__":
    folder = ROOT/"data/collab-graphs"
    folder.mkdir(parents=True, exist_ok=True)
    base = generate()
    base += mixed_assignments(base)
    (folder/"base-designs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in base))
    initial = graph_catalog(base)
    graphs = initial + additional_designs(base + initial)
    validate_shapes(graphs)
    (folder/"core-graphs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in graphs))
    extra=add_placements(graphs)
    (folder/"extra-graphs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in extra))
    graphs=[enrich(g) for g in graphs]+extra
    reserved = {g["execution_shape"]: g for g in graphs}
    new_core = additional_designs(base + list(reserved.values()), LITERATURE, seed=5937301)
    for g in new_core:
        g["split"] = "family-holdout"
    validate_shapes(new_core)
    new_extra = add_placements(new_core, reserved.values(), seed=5937302)
    graphs.extend(enrich(g) for g in new_core)
    graphs.extend(new_extra)
    (folder/"graphs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in graphs))
    print(f"{len({g['shape'] for g in graphs})} distinct shapes, {len(graphs)} assigned graphs")
