
import pandas as pd

df = pd.read_csv("data/dataset_voitures_tunisie.csv")

print("Dataset initial :", df.shape)

# Supprimer les doublons
df = df.drop_duplicates(subset=["source_url"])

# Supprimer les lignes avec des valeurs manquantes
df = df.dropna()

# Verifier les valeurs numeriques
df = df[
    (df["year"] >= 1950) &
    (df["year"] <= 2026) &
    (df["mileage_km"] >= 0) &
    (df["fiscal_power_cv"] > 0) &
    (df["price_dt"] > 0)
]

# Selectionner les variables utiles
features = [
    "brand",
    "model",
    "year",
    "mileage_km",
    "fuel",
    "transmission",
    "fiscal_power_cv",
    "drivetrain"
]

target = "price_dt"

df_ml = df[features + [target]].copy()

df_ml.to_csv(
    "data/dataset_prepare.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== DATASET PREPARE ==========")
print(df_ml.head())

print("\nDimensions finales :", df_ml.shape)

print("\nColonnes utilisees :")
print(df_ml.columns.tolist())

print("\nDataset prepare enregistre avec succes !")
