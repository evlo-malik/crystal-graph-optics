"""Small distance-filter message-passing network for periodic crystal graphs."""
import numpy as np
import torch
from ase.data import atomic_masses, covalent_radii
from torch import nn

from crystals import CUTOFF


class RadialMessage(nn.Module):
    def __init__(self, width, n_basis):
        super().__init__()
        self.filter = nn.Sequential(nn.Linear(n_basis, width), nn.SiLU(), nn.Linear(width, width))
        self.sender = nn.Linear(width, width)
        self.update = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, nodes, edges, basis):
        centers, neighbors = edges
        messages = self.sender(nodes)[neighbors] * self.filter(basis)
        aggregated = torch.zeros_like(nodes).index_add_(0, centers, messages)
        # Square-root normalization retains information about coordination number.
        degree = torch.bincount(centers, minlength=len(nodes)).clamp_min(1)
        aggregated = aggregated / degree.sqrt()[:, None]
        return self.norm(nodes + self.update(torch.cat([nodes, aggregated], dim=1)))


class CrystalNet(nn.Module):
    def __init__(self, width=32, n_basis=12):
        super().__init__()
        self.embedding = nn.Embedding(119, width)
        z = np.arange(119)
        props = np.column_stack((z / 100, atomic_masses[:119] / 240, covalent_radii[:119] / 3))
        self.register_buffer("properties", torch.tensor(np.nan_to_num(props), dtype=torch.float32))
        self.elements = nn.Linear(3, width)
        self.register_buffer("centers", torch.linspace(0, CUTOFF, n_basis))
        self.layers = nn.ModuleList([RadialMessage(width, n_basis) for _ in range(2)])
        self.readout = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, numbers, edges, distances, membership, sizes):
        nodes = self.embedding(numbers) + self.elements(self.properties[numbers])
        basis = torch.exp(-((distances[:, None] - self.centers) / (self.centers[1] - self.centers[0])) ** 2)
        envelope = 0.5 * (torch.cos(torch.pi * distances / CUTOFF) + 1)
        basis = basis * envelope[:, None]
        for layer in self.layers:
            nodes = layer(nodes, edges, basis)
        pooled = nodes.new_zeros((len(sizes), nodes.shape[1])).index_add_(0, membership, nodes)
        return self.readout(pooled / sizes[:, None]).flatten()
