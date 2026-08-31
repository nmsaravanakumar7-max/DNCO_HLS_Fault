"""Cuckoo Search Optimization (CSO) for DNCO hyperparameters."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

@dataclass
class Candidate:
    position: np.ndarray
    fitness: float
    params: dict


def levy_flight(rng: np.random.Generator, dim: int, beta: float = 1.5) -> np.ndarray:
    sigma_u = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
        (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = rng.normal(0, sigma_u, size=dim)
    v = rng.normal(0, 1, size=dim)
    return u / (np.abs(v) ** (1 / beta) + 1e-12)


def decode(position: np.ndarray) -> dict:
    p = np.clip(position, 0.0, 1.0)
    hidden = 64 if p[0] < 0.5 else 128
    lr = 10 ** (-4 + 2 * p[1])           # 1e-4 .. 1e-2
    dropout = 0.40 * p[2]                # 0 .. 0.40
    wd = 10 ** (-6 + 3 * p[3])           # 1e-6 .. 1e-3
    return {"hidden_units": hidden, "learning_rate": float(lr), "dropout": float(dropout), "weight_decay": float(wd)}


def optimize(
    objective: Callable[[dict], float],
    population_size: int = 8,
    iterations: int = 8,
    discovery_probability: float = 0.25,
    levy_beta: float = 1.5,
    seed: int = 42,
) -> Tuple[dict, List[Candidate]]:
    """Minimize objective (validation MSE) with bounded CSO."""
    rng = np.random.default_rng(seed)
    dim = 4
    nests = rng.random((population_size, dim))
    fitness = np.array([objective(decode(n)) for n in nests], dtype=float)

    for _ in range(iterations):
        best = nests[int(np.argmin(fitness))].copy()
        for i in range(population_size):
            step = 0.01 * levy_flight(rng, dim, levy_beta) * (nests[i] - best)
            cand = np.clip(nests[i] + step * rng.normal(size=dim), 0.0, 1.0)
            f = objective(decode(cand))
            j = int(rng.integers(population_size))
            if f < fitness[j]:
                nests[j], fitness[j] = cand, f

        # Abandon a fraction of inferior nests, preserving the current best.
        best_i = int(np.argmin(fitness))
        for i in range(population_size):
            if i != best_i and rng.random() < discovery_probability:
                a, b = rng.choice(population_size, size=2, replace=False)
                cand = np.clip(nests[i] + rng.random(dim) * (nests[a] - nests[b]), 0.0, 1.0)
                f = objective(decode(cand))
                if f < fitness[i]:
                    nests[i], fitness[i] = cand, f

    history = [Candidate(n.copy(), float(f), decode(n)) for n, f in zip(nests, fitness)]
    history.sort(key=lambda c: c.fitness)
    return history[0].params, history
