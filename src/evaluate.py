import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorboardX import SummaryWriter

import log_config  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/model.joblib")
p.add_argument("--test", default="data/processed/test.csv")
p.add_argument("--out", default="reports/metrics.json")
a = p.parse_args()

logger = logging.getLogger("[evaluate.py]")

try:
    df = pd.read_csv(a.test)
except (FileNotFoundError, PermissionError, OSError) as e:
    logger.error(f"Не получилось открыть файл {a.test}: {e}")
    sys.exit(1)

X_test, Y_test = df.drop(columns="haemoglobin"), df["haemoglobin"]

try:
    payload = joblib.load(a.model)
    model = payload["model"]
except (FileNotFoundError, PermissionError, OSError) as e:
    logger.error(f"Не получилось загрузить модель {a.model}: {e}")
    sys.exit(1)

pred = model.predict(X_test)

metrics = {
    "mae": round(float(mean_absolute_error(Y_test, pred)), 4),
    "mse": round(float(mean_squared_error(Y_test, pred)), 4),
    "r2": round(float(r2_score(Y_test, pred)), 4),
}

logger.info(f"Метрики модели: {metrics}")
if metrics["r2"] <= 0.5:
    logger.warning(f"Метрика R2 полученной модели меньше 0.5 ({metrics['r2']})")


with Path("metrics.json").open("w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)


# Сохранение в tensorboard
def flatten_dict(d, parent_key="", sep="."):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


cfg = OmegaConf.load("params.yaml")
hparams = OmegaConf.to_container(cfg, resolve=True)
hparams_flat = flatten_dict(hparams)

writer = SummaryWriter("runs/" + cfg.exp_name)
writer.add_hparams(hparams_flat, metrics)
writer.close()
