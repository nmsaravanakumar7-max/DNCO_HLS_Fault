"""Training and cross-validation for separate CER/DER/SER/HER DNCO models."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
import yaml
from sklearn.metrics import mean_squared_error, r2_score
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from cuckoo_search import optimize
from dataset_builder import GraphSubset, collate_graphs, load_samples, split_indices
from dnco_model import DNCORegressor

TARGETS = ("CER", "DER", "SER", "HER")

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _loader(samples, idx, target, batch_size, shuffle, cer_log):
    return DataLoader(GraphSubset(samples, idx, target, cer_log), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_graphs)


def _predict(model, loader, device, target, cer_log):
    model.eval(); y_true=[]; y_pred=[]; ids=[]
    with torch.no_grad():
        for x, ei, batch, y, did in loader:
            pred = model(x.to(device), ei.to(device), batch.to(device)).cpu().numpy()
            yt = y.numpy()
            if target == "CER" and cer_log:
                pred = np.exp(pred); yt = np.exp(yt)
            y_true.extend(yt.tolist()); y_pred.extend(pred.tolist()); ids.extend(did)
    return np.asarray(y_true), np.asarray(y_pred), ids


def train_once(samples, tr_idx, va_idx, target, params, cfg, seed, epochs=None, save_path=None):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = samples[0].x.shape[1]
    model = DNCORegressor(input_dim, params["hidden_units"], params["dropout"]).to(device)
    opt = Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    scheduler = ReduceLROnPlateau(opt, mode="min", factor=float(cfg["training"]["lr_plateau_factor"]), patience=int(cfg["training"]["lr_plateau_patience"]))
    loss_fn = nn.MSELoss()
    batch_size = int(cfg["training"]["batch_size"])
    cer_log = bool(cfg["data"]["cer_log_transform"])
    tr_loader = _loader(samples, tr_idx, target, batch_size, True, cer_log)
    va_loader = _loader(samples, va_idx, target, batch_size, False, cer_log)
    max_epochs = int(epochs or cfg["training"]["max_epochs"])
    early = int(cfg["training"]["early_stopping_patience"])
    best_loss = float("inf"); best_state = None; stale = 0

    for ep in range(max_epochs):
        model.train()
        for x, ei, batch, y, _ in tr_loader:
            x, ei, batch, y = x.to(device), ei.to(device), batch.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(x, ei, batch)
            loss = loss_fn(pred, y)
            loss.backward(); opt.step()
        model.eval(); losses=[]
        with torch.no_grad():
            for x, ei, batch, y, _ in va_loader:
                pred = model(x.to(device), ei.to(device), batch.to(device))
                losses.append(loss_fn(pred, y.to(device)).item())
        val_loss = float(np.mean(losses)) if losses else float("inf")
        scheduler.step(val_loss)
        if val_loss < best_loss - 1e-10:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= early:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path:
        torch.save({"state_dict": model.state_dict(), "params": params, "input_dim": input_dim, "target": target, "seed": seed}, save_path)
    return model, best_loss


def run_training(designs, metrics, config="config.yaml", preset="paper", prefix="dnco", seed=42):
    with open(config, "r", encoding="utf-8") as f: cfg=yaml.safe_load(f)
    set_seed(seed)
    if preset == "quick":
        q=cfg["quick_preset"]
        cfg["training"]["max_epochs"]=q["max_epochs"]
        cfg["training"]["candidate_epochs"]=q["candidate_epochs"]
        cfg["training"]["early_stopping_patience"]=q["early_stopping_patience"]
        cfg["training"]["lr_plateau_patience"]=q["lr_plateau_patience"]
        cfg["training"]["batch_size"]=q["batch_size"]
        cfg["cuckoo_search"]["population_size"]=q["population_size"]
        cfg["cuckoo_search"]["iterations"]=q["iterations"]

    samples=load_samples(designs, metrics, max_nodes=None)
    dev_idx, test_idx, folds=split_indices(len(samples), cfg["data"]["independent_test_fraction"], cfg["data"]["cross_validation_folds"], seed)
    fold_rows=[]; test_rows=[]; best_params_by_target={}

    for ti, target in enumerate(TARGETS):
        tr0, va0 = folds[0]
        cache={}
        def objective(params):
            key=tuple(sorted((k, round(v, 8) if isinstance(v,float) else v) for k,v in params.items()))
            if key not in cache:
                _, vloss=train_once(samples,tr0,va0,target,params,cfg,seed+ti*1000+len(cache),epochs=cfg["training"]["candidate_epochs"])
                cache[key]=vloss
            return cache[key]
        best_params, history = optimize(objective,
            population_size=int(cfg["cuckoo_search"]["population_size"]),
            iterations=int(cfg["cuckoo_search"]["iterations"]),
            discovery_probability=float(cfg["cuckoo_search"]["discovery_probability"]),
            levy_beta=float(cfg["cuckoo_search"]["levy_beta"]),
            seed=seed+ti)
        best_params_by_target[target]=best_params

        fold_models=[]; fold_scores=[]
        for fi,(tr,va) in enumerate(folds):
            model,_=train_once(samples,tr,va,target,best_params,cfg,seed+ti*100+fi)
            loader=_loader(samples,va,target,cfg["training"]["batch_size"],False,cfg["data"]["cer_log_transform"])
            yt,yp,_=_predict(model,loader,torch.device("cuda" if torch.cuda.is_available() else "cpu"),target,cfg["data"]["cer_log_transform"])
            r2=float(r2_score(yt,yp)); mse=float(mean_squared_error(yt,yp))
            fold_rows.append({"target":target,"fold":fi+1,"r2":r2,"mse":mse,**best_params})
            fold_models.append(model); fold_scores.append(r2)

        best_fold=int(np.argmax(fold_scores))
        model=fold_models[best_fold]
        model_path=f"{prefix}_{target}.pt"
        torch.save({"state_dict":model.state_dict(),"params":best_params,"input_dim":samples[0].x.shape[1],"target":target,"seed":seed},model_path)
        test_loader=_loader(samples,test_idx,target,cfg["training"]["batch_size"],False,cfg["data"]["cer_log_transform"])
        yt,yp,ids=_predict(model,test_loader,torch.device("cuda" if torch.cuda.is_available() else "cpu"),target,cfg["data"]["cer_log_transform"])
        test_rows.append({"target":target,"r2":float(r2_score(yt,yp)),"mse":float(mean_squared_error(yt,yp)),"model":model_path,"selected_fold":best_fold+1})
        with open(f"{prefix}_{target}_test_predictions.csv","w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["design_id","ground_truth","prediction"])
            w.writerows(zip(ids,yt,yp))

    with open(f"{prefix}_fold_metrics.csv","w",newline="",encoding="utf-8") as f:
        fields=["target","fold","r2","mse","hidden_units","learning_rate","dropout","weight_decay"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(fold_rows)
    with open(f"{prefix}_test_metrics.csv","w",newline="",encoding="utf-8") as f:
        fields=["target","r2","mse","model","selected_fold"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(test_rows)
    with open(f"{prefix}_run_metadata.json","w",encoding="utf-8") as f:
        json.dump({"seed":seed,"preset":preset,"n_designs":len(samples),"n_dev":len(dev_idx),"n_test":len(test_idx),"params":best_params_by_target},f,indent=2)
    return fold_rows,test_rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--designs",required=True); p.add_argument("--metrics",required=True)
    p.add_argument("--config",default="config.yaml"); p.add_argument("--preset",choices=["paper","quick"],default="paper")
    p.add_argument("--prefix",default="dnco"); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args(); run_training(a.designs,a.metrics,a.config,a.preset,a.prefix,a.seed)

if __name__=="__main__": main()
