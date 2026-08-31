"""Reproduce/check the manuscript's FI-versus-prediction scaling table."""
from __future__ import annotations

import argparse
import csv
import yaml


def manuscript_speedup(config="config.yaml", output="dnco_speedup.csv"):
    cfg=yaml.safe_load(open(config,"r",encoding="utf-8"))["speedup"]["manuscript_table"]
    rows=[]
    for n,fi,pred in zip(cfg["designs"],cfg["fi_hours"],cfg["prediction_hours"]):
        speed=None if pred in (None,0) else float(fi)/float(pred)
        rows.append({"designs":int(n),"fi_hours":fi,"prediction_hours":pred,"computed_speedup":speed})
    with open(output,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


def marginal_inference_hours(n_designs:int, ms_per_design:float=4.0):
    return n_designs*ms_per_design/1000.0/3600.0


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.yaml"); p.add_argument("--output",default="dnco_speedup.csv")
    a=p.parse_args();
    for r in manuscript_speedup(a.config,a.output): print(r)
if __name__=="__main__": main()
