"""Train and evaluate the crystal graph network on a chemistry-disjoint split."""
import copy
import csv
import hashlib
import json
import os
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from torch.nn import functional as F

from crystals import ROOT, SHA256, batch_graphs, composition_features, make_crystal, records
from model import CrystalNet

SEED = 41
BATCH = 48
MAX_EPOCHS = 28
PATIENCE = 6
OUTPUT = ROOT / "results"


def split_for(system):
    if system == "Hf-O":
        return "hafnia"
    digest = hashlib.sha256(("dielectric-v1/" + system).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if bucket < 0.75 else "validation" if bucket < 0.875 else "test"


def batches(indices):
    for start in range(0, len(indices), BATCH):
        yield indices[start : start + BATCH]


@torch.no_grad()
def predict(network, crystals, indices):
    network.eval()
    values = []
    for ids in batches(indices):
        graphs = [crystals[i].graph for i in ids]
        values.extend(network(*batch_graphs(graphs)).exp().tolist())
    return np.asarray(values)


def scores(actual, predicted):
    errors = actual - predicted
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias_pred_minus_target": float(-np.mean(errors)),
    }


def bootstrap_difference(systems, first_errors, second_errors):
    """Percentile interval over held-out systems, with row-weighted point estimates."""
    groups = defaultdict(list)
    for system, delta in zip(systems, first_errors - second_errors, strict=True):
        groups[system].append(delta)
    sums = np.asarray([sum(g) for g in groups.values()])
    counts = np.asarray([len(g) for g in groups.values()])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    distribution = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(distribution, [0.025, 0.975]).tolist()


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_network(crystals, targets, train_ids, val_ids, seed, verbose=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = CrystalNet()
    # Initial log prediction is scaled to the training set.
    with torch.no_grad():
        network.readout[-1].bias.fill_(np.log(np.median(targets[train_ids])))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.0002)
    log_targets = torch.tensor(np.log(targets), dtype=torch.float32)
    history, best_mae, best_epoch, checkpoint = [], float("inf"), 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        total_loss = 0.0
        for ids in batches(rng.permutation(train_ids)):
            graphs = [crystals[i].graph for i in ids]
            prediction = network(*batch_graphs(graphs))
            loss = F.smooth_l1_loss(prediction, log_targets[ids], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ids)
        val_mae = scores(targets[val_ids], predict(network, crystals, val_ids))["mae"]
        history.append(dict(epoch=epoch, train_log_huber=total_loss / len(train_ids), validation_mae=val_mae))
        if verbose:
            print(f"Epoch {epoch}: validation MAE {val_mae:.4f}", flush=True)
        if val_mae < best_mae:
            best_mae, best_epoch, checkpoint = val_mae, epoch, copy.deepcopy(network.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    network.load_state_dict(checkpoint)
    return network, best_epoch, history


def main():
    started = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    torch.set_num_threads(int(os.environ.get("CRYSTAL_THREADS", "2")))
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(exist_ok=True)
    crystals = [make_crystal(i, struct, n) for i, (struct, n) in records()]
    graph_seconds = time.perf_counter() - started
    targets = np.array([c.index for c in crystals])
    features = np.stack([composition_features(c.graph) for c in crystals])
    split = np.array([split_for(c.system) for c in crystals])
    groups = {name: np.flatnonzero(split == name) for name in ("train", "validation", "test", "hafnia")}
    train_ids, val_ids = groups["train"], groups["validation"]
    assert len({c.row_id for c in crystals}) == 4764 and len(groups["hafnia"]) == 2
    write_csv("split.csv", [dict(row_id=c.row_id, system=c.system, split=s) for c, s in zip(crystals, split, strict=True)])
    print("Prepared", {s: len(ids) for s, ids in groups.items()}, flush=True)

    baseline = ExtraTreesRegressor(n_estimators=180, min_samples_leaf=2, random_state=SEED, n_jobs=2)
    baseline.fit(features[train_ids], targets[train_ids])
    median = np.median(targets[train_ids])
    fit_started = time.perf_counter()
    network, best_epoch, history = fit_network(crystals, targets, train_ids, val_ids, SEED, verbose=True)
    fit_seconds = time.perf_counter() - fit_started
    torch.save(network.state_dict(), OUTPUT / "model.pt")
    write_csv("learning_curve.csv", history)
    metrics, predictions = {}, []
    for name in ("validation", "test", "hafnia"):
        ids = groups[name]
        actual = targets[ids]
        gnn = predict(network, crystals, ids)
        trees = baseline.predict(features[ids])
        metrics[name] = {
            label: scores(actual, vals) for label, vals in
            (("gnn", gnn), ("composition_trees", trees), ("train_median", np.full_like(actual, median)))
        }
        for i, g, b in zip(ids, gnn, trees, strict=True):
            c = crystals[i]
            predictions.append(dict(row_id=c.row_id, system=c.system, formula=c.formula, split=name,
                                    target_n=c.index, gnn_n=g, composition_trees_n=b, train_median_n=median))
        if name == "test":
            metrics[name]["gnn_minus_trees_mae_chemistry_bootstrap_95pct"] = bootstrap_difference(
                [crystals[i].system for i in ids], np.abs(gnn - actual), np.abs(trees - actual))
    write_csv("predictions.csv", predictions)
    report = dict(
        source_sha256=SHA256, start_utc=start_utc, elapsed_seconds=time.perf_counter() - started,
        graph_seconds=graph_seconds, gnn_fit_and_validation_seconds=fit_seconds,
        platform=platform.system(), architecture=platform.machine(), python=platform.python_version(),
        packages={p:version(p) for p in ["torch", "numpy", "ase", "scikit-learn", "scipy"]},
        cpu_threads=torch.get_num_threads(), seed=SEED, parameter_count=sum(p.numel() for p in network.parameters()),
        max_epochs=MAX_EPOCHS, epochs_run=len(history), selected_epoch=best_epoch,
        split_counts={s:dict(crystals=len(ids), systems=len({crystals[i].system for i in ids})) for s, ids in groups.items()},
        train_median=median, metrics=metrics,
    )
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
