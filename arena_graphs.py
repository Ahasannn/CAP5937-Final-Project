"""Generate the MoMArena ML inputs independently of questions, replies or scores."""
import json

from arena_literature import FAMILIES as LITERATURE
from arena_placements import add_placements, enrich
from arena_graph_utils import graph_catalog, read_jsonl, validate_shapes
from design import ROOT
from topology_families import additional_designs

if __name__ == "__main__":
    folder = ROOT/"data/arena-topology"
    base = read_jsonl(folder/"base-designs.jsonl")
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
