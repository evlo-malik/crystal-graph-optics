"""Matched edge ablation on the same split, initial parameters and training protocol."""
import csv
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch

from crystals import ROOT, Graph, make_crystal, records
from train import bootstrap_difference, fit_network, predict, split_for

SEEDS = [11, 41, 83, 127, 173]
OUTPUT = ROOT / "ablation_results"


def without_edges(crystal):
    graph = crystal.graph
    return crystal._replace(graph=Graph(graph.atoms, graph.edges[:, :0], graph.distances[:0]))


def run():
    started = datetime.now(timezone.utc).isoformat()
    torch.set_num_threads(int(os.environ.get("CRYSTAL_THREADS", "2")))
    torch.use_deterministic_algorithms(True)
    crystals = [make_crystal(i, s, n) for i, (s, n) in records()]
    datasets = {"graph": crystals, "edgeless": [without_edges(c) for c in crystals]}
    targets = np.array([c.index for c in crystals])
    split = np.array([split_for(c.system) for c in crystals])
    train, validation, test = (np.flatnonzero(split == s) for s in ("train", "validation", "test"))
    actual = targets[test]
    systems = [crystals[i].system for i in test]
    rows = [dict(row_id=crystals[i].row_id, system=crystals[i].system, target_n=targets[i]) for i in test]
    per_seed, deltas = [], []
    OUTPUT.mkdir(exist_ok=True)
    for seed in SEEDS:
        pair, errors = {"seed": seed}, {}
        for name, data in datasets.items():
            model, epoch, history = fit_network(data, targets, train, validation, seed)
            predicted = predict(model, data, test)
            errors[name] = abs(predicted - actual)
            pair[name] = dict(selected_epoch=epoch, epochs_run=len(history), validation_mae=history[epoch - 1]["validation_mae"],
                              test_mae=float(np.mean(errors[name])))
            for row, value in zip(rows, predicted, strict=True):
                row[f"{name}_{seed}"] = value
            print(f"seed {seed}, {name}, test MAE {np.mean(errors[name]):.5f}", flush=True)
        delta = errors["edgeless"] - errors["graph"]
        deltas.append(delta)
        pair["edgeless_minus_graph_mae"] = float(np.mean(delta))
        pair["chemistry_bootstrap_95pct"] = bootstrap_difference(systems, errors["edgeless"], errors["graph"])
        per_seed.append(pair)

    per_row_mean_improvement = np.mean(deltas, axis=0)
    seed_deltas = [r["edgeless_minus_graph_mae"] for r in per_seed]
    report = {
        "start_utc": started, "seeds": SEEDS, "test_crystals": len(test), "test_chemical_systems": len(set(systems)),
        "split_manifest_sha256": hashlib.sha256((ROOT / "results/split.csv").read_bytes()).hexdigest(),
        "per_seed": per_seed,
        "mean_paired_mae_improvement": float(np.mean(seed_deltas)),
        "sd_of_paired_improvement_across_seeds": float(np.std(seed_deltas, ddof=1)),
        "mean_graph_mae": float(np.mean([r["graph"]["test_mae"] for r in per_seed])),
        "mean_edgeless_mae": float(np.mean([r["edgeless"]["test_mae"] for r in per_seed])),
        "mean_improvement_chemistry_bootstrap_95pct": bootstrap_difference(
            systems, per_row_mean_improvement, np.zeros(len(test))),
    }
    with (OUTPUT / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    verify()


def verify():
    report = json.loads((OUTPUT / "metrics.json").read_text())
    assert hashlib.sha256((ROOT / "results/split.csv").read_bytes()).hexdigest() == report["split_manifest_sha256"]
    with (ROOT / "results/predictions.csv").open() as f:
        original = {int(r["row_id"]): r for r in csv.DictReader(f) if r["split"] == "test"}
    with (OUTPUT / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(original) == len({r["row_id"] for r in rows}) == 539
    deltas = []
    for row in rows:
        ref = original[int(row["row_id"])]
        assert row["system"] == ref["system"] and float(row["target_n"]) == float(ref["target_n"])
        np.testing.assert_allclose(float(row["graph_41"]), float(ref["gnn_n"]), rtol=0, atol=1e-6)
    targets = np.array([float(r["target_n"]) for r in rows])
    systems = [r["system"] for r in rows]
    assert report["seeds"] == [summary["seed"] for summary in report["per_seed"]] == SEEDS
    for summary in report["per_seed"]:
        seed = summary["seed"]
        errors = {}
        for variant in ("graph", "edgeless"):
            predicted = np.array([float(r[f"{variant}_{seed}"]) for r in rows])
            assert np.isfinite(predicted).all()
            errors[variant] = np.abs(predicted - targets)
            np.testing.assert_allclose(errors[variant].mean(), summary[variant]["test_mae"])
        delta = errors["edgeless"] - errors["graph"]
        deltas.append(delta)
        np.testing.assert_allclose(np.mean(delta), summary["edgeless_minus_graph_mae"])
        np.testing.assert_allclose(bootstrap_difference(systems, errors["edgeless"], errors["graph"]),
                                   summary["chemistry_bootstrap_95pct"])
    seed_deltas = np.mean(deltas, axis=1)
    np.testing.assert_allclose(np.mean(seed_deltas), report["mean_paired_mae_improvement"])
    np.testing.assert_allclose(np.std(seed_deltas, ddof=1), report["sd_of_paired_improvement_across_seeds"])
    for variant in ("graph", "edgeless"):
        mean_mae = np.mean([r[variant]["test_mae"] for r in report["per_seed"]])
        np.testing.assert_allclose(mean_mae, report[f"mean_{variant}_mae"])
    np.testing.assert_allclose(bootstrap_difference(systems, np.mean(deltas, axis=0), np.zeros(len(rows))),
                               report["mean_improvement_chemistry_bootstrap_95pct"])
    print("Verified all paired test errors, chemistry intervals and the original graph run at seed 41.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recalculate metrics from stored predictions")
    if parser.parse_args().verify:
        verify()
    else:
        run()
