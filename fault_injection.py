"""Fault-injection campaign interfaces and metric aggregation.

The paper's DNCO targets are design-level rates derived from FI campaigns:
CER, DER, SER, and HER.  This module deliberately keeps the FI ground truth
separate from ML prediction so that no label leakage can occur.
"""
from __future__ import annotations

import csv
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

VALID_OUTCOMES = {"critical", "detected", "silent", "hang", "benign"}


def summarize_outcomes(outcomes: Iterable[str]) -> Dict[str, float]:
    vals = [str(o).strip().lower() for o in outcomes]
    bad = sorted(set(vals) - VALID_OUTCOMES)
    if bad:
        raise ValueError(f"Unknown FI outcomes: {bad}; allowed={sorted(VALID_OUTCOMES)}")
    if not vals:
        raise ValueError("Cannot summarize an empty FI campaign")
    c = Counter(vals)
    n = len(vals)
    return {
        "CER": c["critical"] / n,
        "DER": c["detected"] / n,
        "SER": c["silent"] / n,
        "HER": c["hang"] / n,
        "BENIGN": c["benign"] / n,
        "n_injections": n,
    }


def aggregate_fault_log(input_csv: str | Path, output_csv: str | Path) -> None:
    """Aggregate row-level FI outcomes into one metric row per design.

    Required columns: design_id,outcome. Additional columns are preserved only
    in the source log and are not used by the learner.
    """
    grouped: Dict[str, List[str]] = {}
    with Path(input_csv).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"design_id", "outcome"}.issubset(reader.fieldnames):
            raise ValueError("Fault log must contain columns: design_id,outcome")
        for row in reader:
            grouped.setdefault(row["design_id"], []).append(row["outcome"])

    with Path(output_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["design_id", "CER", "DER", "SER", "HER", "n_injections"])
        writer.writeheader()
        for design_id in sorted(grouped):
            m = summarize_outcomes(grouped[design_id])
            writer.writerow({"design_id": design_id, **{k: m[k] for k in ["CER", "DER", "SER", "HER", "n_injections"]}})


def synthetic_campaign_from_graph(record: dict, injections: int = 400, seed: int = 0) -> Dict[str, float]:
    """Generate deterministic *demo-only* FI labels from structural proxies.

    This is not a substitute for the manuscript's actual FI campaign. It exists
    only so reviewers can execute the complete software stack without access to
    proprietary HLS tool output. Exact paper results require the real FI logs.
    """
    rng = random.Random(seed)
    nodes = record.get("nodes", [])
    edges = record.get("edges", [])
    if not nodes:
        raise ValueError("Graph contains no nodes")
    n = len(nodes)
    e = len(edges)
    rep0 = sum(1 for x in nodes if x.get("replica") == 0)
    rep1 = sum(1 for x in nodes if x.get("replica") == 1)
    shared = n - rep0 - rep1
    directives = record.get("directives", {})
    diversity = float(record.get("diversity", 0.5))
    density = min(1.0, e / max(1.0, n * 2.5))
    imbalance = abs(rep0 - rep1) / max(1, rep0 + rep1)

    # Smooth probabilities chosen to produce realistic regression variation,
    # not to mimic or fabricate any reported numerical result.
    p_critical = max(0.0002, min(0.20, 0.035 * (1 - diversity) + 0.012 * imbalance + 0.006 * density))
    p_detected = max(0.45, min(0.98, 0.72 + 0.23 * diversity - 0.05 * shared / max(1, n)))
    p_hang = max(0.001, min(0.08, 0.012 + 0.025 * density + 0.015 * imbalance))
    p_silent = max(0.001, min(0.15, 0.045 * (1 - diversity) + 0.01 * density))
    total = p_critical + p_detected + p_hang + p_silent
    if total > 0.985:
        scale = 0.985 / total
        p_critical *= scale; p_detected *= scale; p_hang *= scale; p_silent *= scale

    outcomes = []
    for _ in range(injections):
        u = rng.random()
        if u < p_critical:
            outcomes.append("critical")
        elif u < p_critical + p_detected:
            outcomes.append("detected")
        elif u < p_critical + p_detected + p_silent:
            outcomes.append("silent")
        elif u < p_critical + p_detected + p_silent + p_hang:
            outcomes.append("hang")
        else:
            outcomes.append("benign")
    return summarize_outcomes(outcomes)
