import argparse
import logging
import pathlib
import sys

import joblib
import pandas as pd
import xgboost as xgb
from omegaconf import OmegaConf

import log_config  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--train", default="data/processed/train.csv")
p.add_argument("--test", default="data/processed/test.csv")
p.add_argument("--model-out", default="models/model.joblib")
p.add_argument("--n-estimators", type=int, default=100)
p.add_argument("--learning-rate", type=float, default=0.01)
p.add_argument("--max-depth", type=int, default=3)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

logger = logging.getLogger("[train.py]")

logger.info("Начало обучения модели")

try:
    df = pd.read_csv(a.train)
except (FileNotFoundError, PermissionError, OSError) as e:
    logger.error(f"Не получилось открыть файл {a.train}: {e}")
    sys.exit(1)

X_train, Y_train = df.drop(columns="haemoglobin"), df["haemoglobin"]

# категориальные признаки (yes/no, good/poor, present/notpresent) -> бинарные числа
binary_maps = {
    "pus_cell_clumps": {"notpresent": 0, "present": 1},
    "hypertension": {"no": 0, "yes": 1},
    "diabetes_mellitus": {"no": 0, "yes": 1},
    "appetite": {"good": 0, "poor": 1},
    "aanemia": {"no": 0, "yes": 1},
}
for col, mapping in binary_maps.items():
    if col in X_train.columns:
        X_train[col] = X_train[col].map(mapping).fillna(X_train[col])
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce").fillna(0)

cfg = OmegaConf.load("params.yaml")

xgbb = xgb.XGBRegressor(
    n_estimators=cfg.model.n_estimators,
    learning_rate=cfg.model.learning_rate,
    max_depth=cfg.model.max_depth,
    random_state=cfg.seed,
)
xgbb.fit(X_train, Y_train)

pathlib.Path(a.model_out).parent.mkdir(parents=True, exist_ok=True)

payload = {"model": xgbb, "feature_names": X_train.columns}
joblib.dump(payload, a.model_out)

hparams = OmegaConf.to_container(cfg, resolve=True)
logger.info(f"Обучена модель с гиперпараметрами: {hparams}")
