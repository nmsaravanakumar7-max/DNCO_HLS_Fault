"""Dataset loading, validation, split construction, and graph batching."""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import Dataset

from rtl_graph import graph_record_to_tensors, load_jsonl

TARGETS = ("CER", "DER", "SER", "HER")

@dataclass
class Sample:
    design_id: str
    x: torch.Tensor
    edge_index: torch.Tensor
    y: Dict[str, float]
    metadata: dict


def load_metrics(path: str | Path) -> Dict[str, Dict[str, float]]:
    out = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"design_id", *TARGETS}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Metric CSV must contain {sorted(required)}")
        for row in reader:
            did = row["design_id"]
            if did in out:
                raise ValueError(f"Duplicate design_id in metrics: {did}")
            vals = {t: float(row[t]) for t in TARGETS}
            if any(not np.isfinite(v) or v < 0 for v in vals.values()):
                raise ValueError(f"Invalid metric value for {did}: {vals}")
            out[did] = vals
    return out


def load_samples(designs_path: str | Path, metrics_path: str | Path, max_nodes: int | None = None) -> List[Sample]:
    records = load_jsonl(designs_path)
    metrics = load_metrics(metrics_path)
    samples = []
    seen = set()
    for rec in records:
        did = str(rec.get("design_id"))
        if did in seen:
            raise ValueError(f"Duplicate design_id in graph file: {did}")
        seen.add(did)
        if did not in metrics:
            raise ValueError(f"Missing FI metrics for design {did}")
        g = graph_record_to_tensors(rec, max_nodes=max_nodes)
        samples.append(Sample(did, g.x.float(), g.edge_index.long(), metrics[did], g.metadata))
    extra = sorted(set(metrics) - seen)
    if extra:
        raise ValueError(f"Metric file has {len(extra)} designs absent from graph file; first={extra[:3]}")
    return samples


def split_indices(n: int, test_fraction: float = 0.10, folds: int = 5, seed: int = 42):
    if n < max(20, folds * 2):
        raise ValueError("Dataset too small for requested independent split and cross-validation")
    all_idx = np.arange(n)
    dev, test = train_test_split(all_idx, test_size=test_fraction, random_state=seed, shuffle=True)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    cv = []
    for tr_local, va_local in kf.split(dev):
        cv.append((dev[tr_local], dev[va_local]))
    # Leakage checks
    assert set(dev).isdisjoint(set(test))
    for tr, va in cv:
        assert set(tr).isdisjoint(set(va)) and set(tr).isdisjoint(set(test)) and set(va).isdisjoint(set(test))
    return np.array(dev), np.array(test), cv


class GraphSubset(Dataset):
    def __init__(self, samples: Sequence[Sample], indices: Sequence[int], target: str, cer_log_transform: bool = True):
        self.samples = samples
        self.indices = list(map(int, indices))
        self.target = target
        self.cer_log_transform = cer_log_transform
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        s = self.samples[self.indices[i]]
        y = float(s.y[self.target])
        if self.target == "CER" and self.cer_log_transform:
            y = float(np.log(max(y, 1e-8)))
        return s.x, s.edge_index, y, s.design_id


def collate_graphs(items):
    xs, eis, ys, ids = [], [], [], []
    batch = []
    offset = 0
    for bi, (x, ei, y, did) in enumerate(items):
        xs.append(x)
        eis.append(ei + offset if ei.numel() else ei)
        ys.append(y); ids.append(did)
        batch.append(torch.full((x.shape[0],), bi, dtype=torch.long))
        offset += x.shape[0]
    return (
        torch.cat(xs, 0),
        torch.cat(eis, 1) if eis else torch.zeros((2, 0), dtype=torch.long),
        torch.cat(batch, 0),
        torch.tensor(ys, dtype=torch.float32),
        ids,
    )
