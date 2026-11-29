"""Run the saved model on a Matbench row or a crystal structure JSON."""
import argparse
import json
from pathlib import Path

import torch

from crystals import ROOT, batch_graphs, make_crystal, records
from model import CrystalNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--row", type=int, help="Zero-based row ID in matbench_dielectric")
    inputs.add_argument("--structure", type=Path, help="Ordered pymatgen Structure.as_dict() JSON")
    args = parser.parse_args()
    if args.row is not None:
        row = next((values for i, values in records() if i == args.row), None)
        if row is None:
            parser.error("row not in matbench_dielectric")
        structure = row[0]
    else:
        structure = json.loads(args.structure.read_text())
    crystal = make_crystal(-1, structure, float("nan"))
    model = CrystalNet().eval()
    model.load_state_dict(torch.load(ROOT / "results" / "model.pt", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        prediction = model(*batch_graphs([crystal.graph])).exp().item()
    print(json.dumps({"formula": crystal.formula, "predicted_refractive_index": prediction}, indent=2))


if __name__ == "__main__":
    main()
