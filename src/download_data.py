# Télécharge le dataset AI4I 2020 depuis UCI et le sauvegarde en CSV
from ucimlrepo import fetch_ucirepo
import pandas as pd

# Le dataset "AI4I 2020 Predictive Maintenance" porte l'id 601 sur UCI
dataset = fetch_ucirepo(id=601)

# On assemble les variables (X) et les cibles (y) dans un seul tableau
df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

df.to_csv("data/ai4i2020.csv", index=False)
print("Dataset sauvegardé :", df.shape)
print(df.columns.tolist())