"""Single-command entry point for the DNCO reproducibility repository."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from generate_design_space import generate
from speedup_analysis import manuscript_speedup
from statistics_analysis import summarize_fold_metrics
from train_dnco import run_training


def main():
    p=argparse.ArgumentParser(description="Run DNCO graph-learning + CSO reproducibility workflow")
    p.add_argument("--preset",choices=["quick","paper"],default="quick")
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--designs",default=None,help="Real HLS graph JSONL. If omitted, a clearly marked synthetic demo is generated.")
    p.add_argument("--metrics",default=None,help="Real FI metric CSV. If omitted with --designs, synthetic demo labels are generated.")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--prefix",default="dnco")
    a=p.parse_args()

    cfg=yaml.safe_load(open(a.config,"r",encoding="utf-8"))
    if (a.designs is None) != (a.metrics is None):
        raise SystemExit("Provide both --designs and --metrics, or neither for demo mode.")

    designs=a.designs; metrics=a.metrics; demo=False
    if designs is None:
        demo=True
        n=int(cfg["quick_preset"]["demo_designs"] if a.preset=="quick" else cfg["data"]["expected_designs"])
        designs="demo_designs.jsonl"; metrics="demo_fi_metrics.csv"
        generate(n,designs,metrics,seed=a.seed,injections=240 if a.preset=="quick" else 400)
        print("DEMO MODE: generated synthetic graphs/FI metrics. Do not use these files as evidence for manuscript results.")

    folds,tests=run_training(designs,metrics,a.config,a.preset,a.prefix,a.seed)
    stats=summarize_fold_metrics(f"{a.prefix}_fold_metrics.csv",f"{a.prefix}_statistical_summary.csv")
    speed=manuscript_speedup(a.config,f"{a.prefix}_speedup.csv")
    print(json.dumps({"demo":demo,"test_metrics":tests,"cv_statistics":stats,"speedup_rows":speed},indent=2))

if __name__=="__main__": main()
