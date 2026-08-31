"""Fold-level confidence intervals and paired significance tests."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def summarize_fold_metrics(path: str, output: str = "dnco_statistical_summary.csv"):
    grouped=defaultdict(list)
    with Path(path).open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f): grouped[row["target"]].append(float(row["r2"]))
    rows=[]
    for target,vals in grouped.items():
        a=np.asarray(vals,float); n=len(a); mean=float(a.mean()); sd=float(a.std(ddof=1)) if n>1 else 0.0
        crit=float(stats.t.ppf(0.975,n-1)) if n>1 else float("nan")
        half=crit*sd/math.sqrt(n) if n>1 else float("nan")
        rows.append({"target":target,"n_folds":n,"mean_r2":mean,"sd_r2":sd,"ci95_low":mean-half,"ci95_high":mean+half})
    with Path(output).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


def paired_test(dnco_values, baseline_values):
    a=np.asarray(dnco_values,float); b=np.asarray(baseline_values,float)
    if len(a)!=len(b): raise ValueError("Paired test requires the same fold count")
    t,p=stats.ttest_rel(a,b)
    return {"t_statistic":float(t),"p_value":float(p),"significant_p_lt_0_05":bool(p<0.05)}


def main():
    p=argparse.ArgumentParser(); p.add_argument("fold_metrics"); p.add_argument("--output",default="dnco_statistical_summary.csv")
    a=p.parse_args(); rows=summarize_fold_metrics(a.fold_metrics,a.output); print(rows)
if __name__=="__main__": main()
