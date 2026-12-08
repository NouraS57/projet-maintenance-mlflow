# Prédiction de pannes de machines avec MLflow

Projet réalisé dans le module « Statistiques et Machine Learning pour la Data »
(EST Tétouan, filière IDBI, 2026/2027), par JANUS Jinane et SEDDOUKI Noura.

## Problématique
Peut-on prédire qu'une machine va tomber en panne à partir de ses mesures
(températures, vitesse de rotation, couple, usure de l'outil) ?
Les pannes sont rares (3,39 % des cas), donc l'accuracy est trompeuse :
nous évaluons surtout le recall, le F1-score et le ROC-AUC.

## Dataset
AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository) :
10 000 machines, 6 variables d'entrée.
Source : https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Les colonnes TWF, HDF, PWF, OSF et RNF décrivent le type de panne : elles sont
retirées avant l'entraînement pour éviter le data leakage.

## Installation
```bash
python -m venv venv
venv\Scripts\activate        # Windows (Mac/Linux : source venv/bin/activate)
pip install -r requirements.txt
python src/download_data.py
```

## Utilisation (dans l'ordre)
python src/preprocessing.py           # vérifie le prétraitement
python src/mlflow_manual.py           # suivi manuel : 3 Runs de référence

Puis, dans VS Code ou Jupyter, exécuter les notebooks dans l'ordre :
1. notebooks/eda.ipynb                # analyse exploratoire
2. notebooks/01_entrainement.ipynb    # 3 modèles comparés
3. notebooks/02_autolog.ipynb         # suivi automatique
4. notebooks/03_registry.ipynb        # meilleur modèle dans le Registry
5. notebooks/04_prediction.ipynb      # chargement + nouvelles prédictions

mlflow ui --backend-store-uri sqlite:///mlflow.db

## Structure du projet
```
data/        dataset et figures de l'EDA
notebooks/   eda.ipynb (analyse exploratoire)
src/         scripts Python (téléchargement, prétraitement, entraînement)
```

## Choix techniques
- `random_state=42` partout pour des résultats reproductibles
- séparation train/test stratifiée (80 % / 20 %) avant tout calcul
- normalisation et encodage dans un Pipeline, appris sur le train uniquement
- `class_weight="balanced"` pour compenser le déséquilibre des classes
- modèle retenu : Gradient Boosting (recall 0,868, ROC-AUC 0,964),
  enregistré sous `maintenance-predictive-model@champion`