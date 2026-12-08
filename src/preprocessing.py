# Prétraitement du dataset AI4I 2020 (maintenance prédictive)
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Paramètres fixes (reproductibilité) ---
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ai4i2020.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "Machine failure"
# Ces 5 colonnes décrivent le type de panne : elles révèlent la réponse (data leakage)
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUM_COLS = ["Air temperature", "Process temperature",
            "Rotational speed", "Torque", "Tool wear"]
CAT_COLS = ["Type"]


def load_data():
    """Charge le CSV."""
    return pd.read_csv(DATA_PATH)


def split_data(df):
    """Retire les colonnes qui trichent, puis sépare train / test.

    La séparation est faite AVANT tout calcul (moyenne, écart-type...),
    et stratifiée pour garder ~3,4 % de pannes dans chaque ensemble.
    """
    X = df.drop(columns=[TARGET] + LEAKAGE_COLS)
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor():
    """Normalise les variables numériques et encode 'Type'.

    Le transformateur est renvoyé NON entraîné : il sera placé dans un Pipeline
    avec le modèle, donc il apprendra ses paramètres sur le train uniquement.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def get_data():
    """Fonction utilisée par train.py : renvoie X_train, X_test, y_train, y_test."""
    return split_data(load_data())


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()
    print("Train :", X_train.shape, "| Test :", X_test.shape)
    print("Colonnes utilisées :", X_train.columns.tolist())
    print("% de pannes - train :", round(y_train.mean() * 100, 2))
    print("% de pannes - test  :", round(y_test.mean() * 100, 2))