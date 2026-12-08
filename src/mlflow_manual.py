# Suivi MANUEL des expériences avec MLflow (log_param, log_metric, log_artifact)
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on sauvegarde seulement les images
import matplotlib.pyplot as plt
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from preprocessing import RANDOM_STATE, TEST_SIZE, build_preprocessor, get_data

# Backend Store : base SQLite locale (le fichier mlflow.db à la racine)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("maintenance-predictive-manuel")


def run_experiment(C):
    X_train, X_test, y_train, y_test = get_data()

    # Pipeline : le prétraitement apprend sur le train uniquement
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(C=C, class_weight="balanced",
                                     max_iter=1000, random_state=RANDOM_STATE)),
    ])

    with mlflow.start_run(run_name=f"logreg_C={C}"):
        # --- 1. Paramètres ---
        mlflow.log_param("model_type", "LogisticRegression")   # un seul paramètre
        mlflow.log_params({                                     # plusieurs d'un coup
            "C": C,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        })

        # --- 2. Entraînement et prédictions ---
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        # --- 3. Métriques ---
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba))  # une seule
        mlflow.log_metrics({                                          # plusieurs d'un coup
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        })

        # --- 4. Artefacts (fichiers) ---
        with tempfile.TemporaryDirectory() as tmp:
            # Matrice de confusion
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
            ax.set_title(f"Matrice de confusion (C={C})")
            cm_path = Path(tmp) / "confusion_matrix.png"
            fig.savefig(cm_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            mlflow.log_artifact(str(cm_path))

            # Rapport de classification
            report_path = Path(tmp) / "classification_report.txt"
            report_path.write_text(classification_report(y_test, y_pred))
            mlflow.log_artifact(str(report_path))

        print(f"C={C} -> recall={recall_score(y_test, y_pred):.3f} | "
              f"f1={f1_score(y_test, y_pred):.3f} | "
              f"roc_auc={roc_auc_score(y_test, y_proba):.3f}")


if __name__ == "__main__":
    for c in [0.01, 0.1, 1.0]:
        run_experiment(c)