"""Verified Matbench dielectric records and periodic radius graphs."""
import gzip
import hashlib
import json
from collections import Counter
from functools import reduce
from math import gcd
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_masses, covalent_radii
from ase.neighborlist import neighbor_list

URL = "https://ml.materialsproject.org/projects/matbench_dielectric.json.gz"
SHA256 = "83befa09bc2ec2f4b6143afc413157827a90e5e2e42c1eb507ccfa01bf26a1d6"
CUTOFF = 4.0  # Angstrom
ROOT = Path(__file__).resolve().parent


class Graph(NamedTuple):
    atoms: torch.Tensor
    edges: torch.Tensor
    distances: torch.Tensor


class Crystal(NamedTuple):
    row_id: int
    formula: str
    system: str
    index: float
    graph: Graph


def records():
    archive = ROOT / "data" / "matbench_dielectric.json.gz"
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():
        payload = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Matminer archive SHA-256 mismatch")
    if not archive.exists():
        archive.write_bytes(payload)
    table = json.loads(gzip.decompress(payload))
    assert table["columns"] == ["structure", "n"] and len(table["data"]) == 4764
    return zip(table["index"], table["data"], strict=True)


def make_crystal(row_id, structure, target):
    symbols, fractional = [], []
    for site in structure["sites"]:
        (species,) = site["species"]  # archive contains ordered sites
        if species["occu"] != 1:
            raise ValueError(f"Partial site occupancy in row {row_id}")
        symbols.append(species["element"])
        fractional.append(site["abc"])
    atoms = Atoms(symbols, scaled_positions=fractional, cell=structure["lattice"]["matrix"], pbc=True)
    centers, neighbors, distances = neighbor_list("ijd", atoms, CUTOFF, self_interaction=False)
    graph = Graph(
        torch.tensor(atoms.numbers, dtype=torch.long),
        torch.from_numpy(np.stack([centers, neighbors])).long(),
        torch.tensor(distances, dtype=torch.float32),
    )
    counts = Counter(symbols)
    divisor = reduce(gcd, counts.values())
    formula = "".join(s + (str(v // divisor) if v != divisor else "") for s, v in sorted(counts.items()))
    return Crystal(int(row_id), formula, "-".join(sorted(counts)), float(target), graph)


def composition_features(graph):
    numbers = graph.atoms.numpy()
    fractions = np.bincount(numbers, minlength=119) / numbers.size
    properties = np.column_stack((numbers, atomic_masses[numbers], covalent_radii[numbers]))
    summaries = [f(properties, axis=0) for f in (np.mean, np.std, np.min, np.max)]
    return np.concatenate([fractions, *summaries])


def batch_graphs(graphs):
    sizes = [len(g.atoms) for g in graphs]
    offsets = np.cumsum([0, *sizes[:-1]])
    edges = torch.cat([g.edges + int(offset) for g, offset in zip(graphs, offsets, strict=True)], dim=1)
    return (
        torch.cat([g.atoms for g in graphs]),
        edges,
        torch.cat([g.distances for g in graphs]),
        torch.repeat_interleave(torch.arange(len(graphs)), torch.tensor(sizes)),
        torch.tensor(sizes),
    )
