import argparse, pathlib
import kagglehub
from kagglehub import KaggleDatasetAdapter
import log_config
import logging
import sys

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/raw/dataset.csv")
a = p.parse_args()

logger = logging.getLogger("[load_dataset.py]")

logger.info(f"Начало процесса загрузки датасета из kaggle")

df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "mansoordaku/ckdisease",
  "kidney_disease.csv")

pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
logger.info(f"Датасет успешно загружен из kaggle в {a.out}")