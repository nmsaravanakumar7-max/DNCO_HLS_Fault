"""Independent utilities for regression metrics and saved-model inference."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    y_true=np.asarray(y_true,float); y_pred=np.asarray(y_pred,float)
    if y_true.size != y_pred.size or y_true.size < 2:
        raise ValueError("y_true and y_pred must have equal length >=2")
    return {
        "R2": float(r2_score(y_true,y_pred)),
        "MSE": float(mean_squared_error(y_true,y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true,y_pred))),
        "MAE": float(mean_absolute_error(y_true,y_pred)),
    }


def score_prediction_csv(path):
    yt=[]; yp=[]
    with Path(path).open(newline="",encoding="utf-8") as f:
        r=csv.DictReader(f)
        for row in r:
            yt.append(float(row["ground_truth"])); yp.append(float(row["prediction"]))
    return regression_metrics(yt,yp)


def main():
    p=argparse.ArgumentParser(); p.add_argument("prediction_csv")
    a=p.parse_args(); print(score_prediction_csv(a.prediction_csv))
if __name__=="__main__": main()
