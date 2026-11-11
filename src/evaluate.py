import argparse, json, pathlib
import joblib, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorboardX import SummaryWriter
from omegaconf import OmegaConf

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/model.joblib")
p.add_argument("--test", default="data/processed/test.csv")
p.add_argument("--out", default="reports/metrics.json")
a = p.parse_args()

df = pd.read_csv(a.test)
X_test, Y_test = df.drop(columns="serum_creatinine"), df["serum_creatinine"]

model = joblib.load(a.model)
pred = model.predict(X_test)

metrics = {
    "mae": round(float(mean_absolute_error(Y_test, pred)), 4),
    "mse": round(float(mean_squared_error(Y_test, pred)), 4),
    "r2": round(float(r2_score(Y_test, pred)), 4),
}

json.dump(metrics, open("metrics.json", "w"), indent=2)

print(f"[evaluate] {metrics} -> {a.out}")

#Сохранение в tensorboard
def flatten_dict(d, parent_key='', sep='.'):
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
hparams_flat = flatten_dict(hparams )

writer = SummaryWriter('runs/'+cfg.exp_name)
print(f"[train] {hparams_flat}")
writer.add_hparams(hparams_flat, metrics)
writer.close()
