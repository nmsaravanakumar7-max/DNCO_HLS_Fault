"""Small deterministic tests; run with: python test_pipeline.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from dataset_builder import collate_graphs, load_samples, split_indices
from dnco_model import DNCORegressor
from fault_injection import summarize_outcomes
from generate_design_space import generate
from speedup_analysis import marginal_inference_hours


def test_metrics():
    m=summarize_outcomes(["critical","detected","detected","silent","hang","benign"])
    assert abs(m["CER"]-1/6)<1e-12 and abs(sum(m[k] for k in ["CER","DER","SER","HER","BENIGN"])-1)<1e-12


def test_split_no_leakage():
    dev,test,folds=split_indices(100,0.10,5,42)
    assert len(test)==10 and set(dev).isdisjoint(test)
    for tr,va in folds:
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(test) and set(va).isdisjoint(test)


def test_end_to_end_shapes():
    with tempfile.TemporaryDirectory() as d:
        dp=Path(d)/"d.jsonl"; mp=Path(d)/"m.csv"
        generate(24,str(dp),str(mp),seed=7,injections=40)
        s=load_samples(dp,mp)
        x,ei,batch,y,ids=collate_graphs([(s[0].x,s[0].edge_index,s[0].y["DER"],s[0].design_id),(s[1].x,s[1].edge_index,s[1].y["DER"],s[1].design_id)])
        model=DNCORegressor(x.shape[1],64,0.0)
        out=model(x,ei,batch)
        assert tuple(out.shape)==(2,) and torch.isfinite(out).all()


def test_speed_conversion():
    assert abs(marginal_inference_hours(1000,4.0)-4/3600)<1e-12

if __name__=="__main__":
    test_metrics(); test_split_no_leakage(); test_end_to_end_shapes(); test_speed_conversion(); print("All tests passed.")
