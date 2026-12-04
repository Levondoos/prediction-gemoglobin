import argparse
import logging
import pathlib
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

import log_config  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--input", default="data/raw/dataset.csv")
p.add_argument("--outdir", default="data/processed")
a = p.parse_args()

logger = logging.getLogger("[prepare.py]")

logger.info("Начало процесса составления выборок")

try:
    df = pd.read_csv(a.input)
except (FileNotFoundError, PermissionError, OSError) as e:
    logger.error(f"Не получилось открыть файл {a.input}: {e}")
    sys.exit(1)

columns = ["al", "sg", "pcc", "htn", "dm", "appet", "ane", "hemo", "classification"]

new_name_columns = [
    "albumin",
    "specific_gravity",
    "pus_cell_clumps",
    "hypertension",
    "diabetes_mellitus",
    "appetite",
    "aanemia",
    "haemoglobin",
    "class",
]


def preprocess_columns(df, col, nn_col):
    df = df[col].copy()
    df.columns = nn_col
    df["class"] = df["class"].replace(to_replace={"ckd\t": "ckd", "notckd": "not ckd"})
    df["class"] = df["class"].map({"ckd": 1, "not ckd": 0})
    df["class"] = pd.to_numeric(df["class"], errors="coerce")
    return df


df = preprocess_columns(df, col=columns, nn_col=new_name_columns)

cat_cols = [col for col in df.columns if (df[col].dtype == "str")]
num_cols = [col for col in df.columns if (df[col].dtype != "str")]


def remove_v(df):
    df_v = df[df["class"] == 1].copy()

    df_vt = df_v[(df_v["haemoglobin"] >= 4)]
    df_v = pd.concat([df_vt, df_v[df_v["haemoglobin"].isna()][0:20]], axis=0)

    return pd.concat([df_v, df[df["class"] == 0]], axis=0)


df_f = remove_v(df)

df_test = df_f.dropna().sample(frac=0.30, random_state=42).reset_index(drop=True)
df_train = pd.concat([df_f, df_test]).drop_duplicates(keep=False)

# заполнение пропусков
df_train = df_train.dropna(subset=["haemoglobin"])

dff_o = df_train[df_train["class"] == 1].copy()
dff_p = df_train[df_train["class"] == 0].copy()

dff_o["specific_gravity"] = dff_o["specific_gravity"].fillna(1.025)
dff_p["specific_gravity"] = dff_p["specific_gravity"].fillna(1.01)

dff_o["albumin"] = dff_o["albumin"].fillna(0)
dff_p["albumin"] = dff_p["albumin"].fillna(2)

for i in cat_cols:
    dff_p[i] = dff_p[i].fillna(dff_p[i].mode()[0])
    dff_o[i] = dff_o[i].fillna(dff_o[i].mode()[0])

f_d = pd.concat([dff_o, dff_p], ignore_index=True)
# нормализация
df_ob = pd.concat([df_test, f_d], axis=0)
df_ob = df_ob.drop("class", axis=1)
le = LabelEncoder()
for i in cat_cols:
    df_ob[i] = le.fit_transform(df_ob[i])

cel_col = df_ob.pop("haemoglobin")
preprocessor = ColumnTransformer(
    transformers=[("num", MinMaxScaler(), ["specific_gravity", "albumin"])],
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")

# Применяем ко всему датафрейму
df_ob = preprocessor.fit_transform(df_ob)
df_ob["haemoglobin"] = cel_col

joblib.dump(preprocessor, "models/scaler.joblib")

net = df_test.shape[0]
test = df_ob[:net]
train = df_ob[net:]

outdir = pathlib.Path(a.outdir)
outdir.mkdir(parents=True, exist_ok=True)
train.to_csv(outdir / "train.csv", index=False)
test.to_csv(outdir / "test.csv", index=False)
logger.info(f"Выборки успешно сохранены в {a.outdir}")
