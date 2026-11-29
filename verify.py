"""Check periodic topology, split isolation, saved predictions and their reported errors."""
import csv
import json
from collections import defaultdict

import numpy as np
import torch

from crystals import ROOT, batch_graphs, make_crystal, records
from model import CrystalNet
from train import split_for


def read_csv(name):
    with (ROOT / "results" / name).open() as handle:
        return list(csv.DictReader(handle))


def main():
    # Six distinct neighboring images exist even though this cubic cell has one atom.
    site = {"species": [{"element": "Si", "occu": 1}], "abc": [0.1, 0.2, 0.3]}
    simple = {"lattice": {"matrix": (3.5 * np.eye(3)).tolist()}, "sites": [site]}
    origin = make_crystal(0, simple, 0).graph
    assert origin.edges.shape == (2, 6)
    assert torch.allclose(origin.distances, torch.full((6,), 3.5))

    manifest = read_csv("split.csv")
    assert len(manifest) == len({r["row_id"] for r in manifest}) == 4764
    assert all(split_for(r["system"]) == r["split"] for r in manifest)
    assert [r["system"] for r in manifest if r["split"] == "hafnia"] == ["Hf-O"] * 2

    predictions = read_csv("predictions.csv")
    stored = {int(r["row_id"]): r for r in predictions}
    assert set(stored) == {int(r["row_id"]) for r in manifest if r["split"] != "train"}
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    errors = defaultdict(list)
    for r in predictions:
        for model, col in [("gnn", "gnn_n"), ("composition_trees", "composition_trees_n"), ("train_median", "train_median_n")]:
            errors[(r["split"], model)].append(abs(float(r["target_n"]) - float(r[col])))
    for (split, model), values in errors.items():
        assert np.isclose(np.mean(values), metrics["metrics"][split][model]["mae"])

    model = CrystalNet().eval()
    model.load_state_dict(torch.load(ROOT / "results" / "model.pt", weights_only=True))
    with torch.inference_mode():
        for i, (struct, n) in records():
            if i not in stored:
                continue
            assert stored[i]["target_n"] == str(n) or np.isclose(float(stored[i]["target_n"]), n)
            if stored[i]["split"] != "hafnia":
                continue
            expected = float(stored[i]["gnn_n"])
            for sites in [struct["sites"], list(reversed(struct["sites"]))]:
                graph = make_crystal(i, {**struct, "sites": sites}, n).graph
                actual = model(*batch_graphs([graph])).exp().item()
                assert abs(actual - expected) < 1e-5
    print("Verified periodic neighbors, split membership, evaluation rows, all aggregate MAEs and both saved hafnia predictions.")


if __name__ == "__main__":
    main()
