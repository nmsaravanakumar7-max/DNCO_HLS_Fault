"""Create a deterministic demo HLS/DMR design space.

The generated graphs reproduce the *shape of the software workflow* described
in the manuscript: independent directives diversify two functionally equivalent
DMR replicas, graph structure is extracted, and FI-derived labels are attached.
They are synthetic demonstration data and must never be represented as the
paper's experimental dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from fault_injection import synthetic_campaign_from_graph
from rtl_graph import save_jsonl

DIRECTIVES = ["inline", "expression_balance", "allocation_limit", "pipeline", "dataflow", "unroll_2", "unroll_3", "unroll_5", "unroll_7"]
GATES = ["AND", "OR", "XOR", "NAND", "NOR", "XNOR", "NOT", "BUF", "MUX", "ADD", "REG", "CMP"]


def _replica(rng: random.Random, rid: int, prefix: str, base_nodes: int, chosen: set[str]):
    # Directive-dependent perturbation changes structure without changing the
    # abstract function label. This mirrors HLS implementation diversity.
    delta = sum({"pipeline": 3, "dataflow": 2, "inline": -1, "expression_balance": 1}.get(d.split("_")[0], 0) for d in chosen)
    unroll = max([int(d.split("_")[1]) for d in chosen if d.startswith("unroll_")] or [1])
    n = max(10, min(95, base_nodes + delta + min(12, unroll)))
    nodes = []
    edges = []
    for i in range(n):
        g = rng.choice(GATES)
        nodes.append({
            "id": f"{prefix}_{i}", "type": g, "delay": round(rng.uniform(0.2, 2.0), 4),
            "primary_input": i < 3, "primary_output": i == n - 1,
            "replica": rid, "control": g in {"REG", "CMP"},
        })
        if i > 0:
            fanin = 1 if i < 3 else rng.randint(1, min(3, i))
            for src in rng.sample(range(i), fanin):
                edges.append([f"{prefix}_{src}", f"{prefix}_{i}"])
    return nodes, edges


def make_design(idx: int, rng: random.Random) -> dict:
    base_nodes = rng.randint(22, 54)
    k0 = rng.randint(2, 5); k1 = rng.randint(2, 5)
    d0 = set(rng.sample(DIRECTIVES, k0))
    d1 = set(rng.sample(DIRECTIVES, k1))
    # Jaccard-distance style diversity of directive sets, blended with size variation.
    union = len(d0 | d1); inter = len(d0 & d1)
    directive_div = 1.0 - inter / max(1, union)
    n0, e0 = _replica(rng, 0, "r0", base_nodes, d0)
    n1, e1 = _replica(rng, 1, "r1", base_nodes, d1)
    size_div = abs(len(n0) - len(n1)) / max(1, max(len(n0), len(n1)))
    diversity = max(0.0, min(1.0, 0.82 * directive_div + 0.18 * size_div))
    nodes = n0 + n1 + [
        {"id": "cmp", "type": "CMP", "delay": 0.6, "primary_input": False, "primary_output": True, "replica": "shared", "control": True},
        {"id": "out", "type": "BUF", "delay": 0.1, "primary_input": False, "primary_output": True, "replica": "shared", "control": False},
    ]
    edges = e0 + e1 + [[n0[-1]["id"], "cmp"], [n1[-1]["id"], "cmp"], [n0[-1]["id"], "out"]]
    return {
        "design_id": f"D{idx:04d}", "nodes": nodes, "edges": edges,
        "directives": {"replica_0": sorted(d0), "replica_1": sorted(d1)},
        "diversity": round(diversity, 6), "synthetic_demo": True,
    }


def generate(n: int, designs_path: str, metrics_path: str, seed: int = 42, injections: int = 400):
    rng = random.Random(seed)
    records = [make_design(i + 1, rng) for i in range(n)]
    save_jsonl(records, designs_path)
    with Path(metrics_path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["design_id", "CER", "DER", "SER", "HER", "n_injections", "synthetic_demo"])
        writer.writeheader()
        for i, r in enumerate(records):
            m = synthetic_campaign_from_graph(r, injections=injections, seed=seed * 100000 + i)
            writer.writerow({
                "design_id": r["design_id"], **{k: m[k] for k in ["CER", "DER", "SER", "HER", "n_injections"]},
                "synthetic_demo": True,
            })
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1022)
    p.add_argument("--designs", default="demo_designs.jsonl")
    p.add_argument("--metrics", default="demo_fi_metrics.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--injections", type=int, default=400)
    args = p.parse_args()
    generate(args.n, args.designs, args.metrics, args.seed, args.injections)
    print(f"Generated {args.n} synthetic demo designs -> {args.designs}, {args.metrics}")
    print("WARNING: demo labels are synthetic and are not the manuscript's experimental FI data.")

if __name__ == "__main__":
    main()
