"""RTL/logic graph utilities for the DNCO reproducibility workflow.

The manuscript describes each HLS-generated RTL design using node features and
an adjacency representation.  This module provides a transparent, dependency-
light implementation that keeps connectivity as an edge list internally while
remaining mathematically equivalent to a sparse adjacency matrix.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

GATE_TYPES = [
    "AND", "OR", "XOR", "NAND", "NOR", "XNOR", "NOT", "BUF", "MUX",
    "ADD", "MUL", "REG", "CMP", "OTHER",
]
GATE_INDEX = {g: i for i, g in enumerate(GATE_TYPES)}


@dataclass
class GraphTensor:
    design_id: str
    x: torch.Tensor
    edge_index: torch.Tensor
    metadata: dict


def _gate_bucket(name: str) -> str:
    n = name.upper()
    aliases = {
        "INV": "NOT", "INVERTER": "NOT", "DFF": "REG", "FF": "REG",
        "REGISTER": "REG", "COMPARATOR": "CMP", "MUX2": "MUX",
    }
    if n in aliases:
        return aliases[n]
    for g in GATE_TYPES[:-1]:
        if n == g or n.startswith(g):
            return g
    return "OTHER"


def graph_record_to_tensors(record: dict, max_nodes: int | None = None) -> GraphTensor:
    """Convert a JSON graph record to tensors.

    Node features follow the manuscript's structural description: logic type,
    input/output connectivity, primary-I/O association, delay, and replica tag.
    The manuscript's ambiguous statement that the network has "818 input nodes"
    is handled as an optional maximum-node reference, not as 818 features per
    node.  No graph is silently truncated unless max_nodes is explicitly set.
    """
    nodes = list(record["nodes"])
    if max_nodes is not None and len(nodes) > max_nodes:
        raise ValueError(
            f"Design {record.get('design_id')} has {len(nodes)} nodes, exceeding "
            f"configured max_nodes={max_nodes}; refusing silent truncation."
        )

    id_to_idx = {str(n["id"]): i for i, n in enumerate(nodes)}
    edges = [(str(a), str(b)) for a, b in record.get("edges", []) if str(a) in id_to_idx and str(b) in id_to_idx]
    indeg = np.zeros(len(nodes), dtype=np.float32)
    outdeg = np.zeros(len(nodes), dtype=np.float32)
    for a, b in edges:
        outdeg[id_to_idx[a]] += 1
        indeg[id_to_idx[b]] += 1

    max_degree = max(1.0, float(max(indeg.max(initial=0), outdeg.max(initial=0))))
    delays = np.array([float(n.get("delay", 0.0)) for n in nodes], dtype=np.float32)
    delay_scale = max(1e-9, float(delays.max(initial=0.0)))

    # 14 one-hot gate types + 7 structural scalars = 21 dimensions.
    feats = np.zeros((len(nodes), len(GATE_TYPES) + 7), dtype=np.float32)
    for i, n in enumerate(nodes):
        feats[i, GATE_INDEX[_gate_bucket(str(n.get("type", "OTHER")))]] = 1.0
        base = len(GATE_TYPES)
        feats[i, base + 0] = indeg[i] / max_degree
        feats[i, base + 1] = outdeg[i] / max_degree
        feats[i, base + 2] = float(bool(n.get("primary_input", False)))
        feats[i, base + 3] = float(bool(n.get("primary_output", False)))
        feats[i, base + 4] = float(n.get("delay", 0.0)) / delay_scale
        replica = n.get("replica", "shared")
        feats[i, base + 5] = 1.0 if replica == 0 else (0.0 if replica == 1 else 0.5)
        feats[i, base + 6] = float(n.get("control", False))

    if edges:
        ei = np.array([[id_to_idx[a], id_to_idx[b]] for a, b in edges], dtype=np.int64).T
    else:
        ei = np.zeros((2, 0), dtype=np.int64)

    return GraphTensor(
        design_id=str(record.get("design_id", "unknown")),
        x=torch.from_numpy(feats),
        edge_index=torch.from_numpy(ei),
        metadata={k: v for k, v in record.items() if k not in {"nodes", "edges"}},
    )


def adjacency_matrix(record: dict) -> np.ndarray:
    """Return a dense adjacency matrix for inspection/export only."""
    nodes = list(record["nodes"])
    m = {str(n["id"]): i for i, n in enumerate(nodes)}
    a = np.zeros((len(nodes), len(nodes)), dtype=np.uint8)
    for src, dst in record.get("edges", []):
        if str(src) in m and str(dst) in m:
            a[m[str(src)], m[str(dst)]] = 1
    return a


def load_jsonl(path: str | Path) -> List[dict]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}") from e
    return out


def save_jsonl(records: Iterable[dict], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def parse_structural_verilog(text: str, design_id: str = "verilog_design") -> dict:
    """Parse a conservative subset of structural Verilog into a graph record.

    This parser is intentionally strict and intended for simple gate-level or
    flattened educational netlists. Vendor-specific primitives should be
    normalized/exported by the HLS/synthesis tool before use.
    """
    decl_re = re.compile(r"\b(input|output|wire)\b\s+(?:\[[^\]]+\]\s*)?([^;]+);", re.I)
    inst_re = re.compile(r"^\s*([A-Za-z_][\w$]*)\s+(?:[A-Za-z_][\w$]*\s*)?\((.*)\)\s*;\s*$")
    nets = {"input": set(), "output": set(), "wire": set()}
    for kind, names in decl_re.findall(text):
        for name in names.split(","):
            nets[kind.lower()].add(name.strip())

    nodes = []
    edges = []
    producer: Dict[str, str] = {}
    pending_inputs: List[Tuple[str, List[str]]] = []

    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.split("//", 1)[0].strip()
        if not line or line.startswith(("module ", "endmodule", "input ", "output ", "wire ")):
            continue
        m = inst_re.match(line)
        if not m:
            continue
        cell, argstr = m.groups()
        gate = _gate_bucket(cell)
        # Positional primitive convention: first argument is output.
        args = [a.strip() for a in argstr.split(",")]
        args = [re.sub(r"\.\w+\s*\(([^)]+)\)", r"\1", a).strip() for a in args]
        if not args:
            continue
        nid = f"g{len(nodes)}"
        out_net, in_nets = args[0], args[1:]
        nodes.append({
            "id": nid, "type": gate, "delay": 1.0,
            "primary_input": False, "primary_output": out_net in nets["output"],
            "replica": "shared",
        })
        producer[out_net] = nid
        pending_inputs.append((nid, in_nets))

    # Materialize primary inputs as nodes so connectivity is explicit.
    for pin in sorted(nets["input"]):
        nid = f"pi_{pin}"
        nodes.append({"id": nid, "type": "BUF", "delay": 0.0, "primary_input": True, "primary_output": False, "replica": "shared"})
        producer[pin] = nid

    for dst, in_nets in pending_inputs:
        for net in in_nets:
            src = producer.get(net)
            if src is not None and src != dst:
                edges.append([src, dst])

    if not nodes:
        raise ValueError("No structural gate instances were recognized in the supplied Verilog.")
    return {"design_id": design_id, "nodes": nodes, "edges": edges, "source": "structural_verilog"}
