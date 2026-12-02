
import pandas as pd

# ==========================================
# 1. CHARGEMENT DU DATASET BRUT
# ==========================================

INPUT_FILE = "data/dataset_voitures_tunisie.csv"
OUTPUT_FILE = "data/dataset_prepare.csv"

df = pd.read_csv(INPUT_FILE)

print("========== PREPARATION DES DONNEES ==========")
print("Dataset initial :", df.shape)

# ==========================================
# 2. SUPPRESSION DES DOUBLONS
# ==========================================

initial_rows = len(df)

# Supprimer les annonces ayant la même URL
if "source_url" in df.columns:
    df = df.drop_duplicates(subset=["source_url"])

url_duplicates_removed = initial_rows - len(df)

print(f"Doublons source_url supprimes : {url_duplicates_removed}")

# ==========================================
# 3. GESTION DES VALEURS MANQUANTES
# ==========================================

before_missing = len(df)

df = df.dropna()

missing_rows_removed = before_missing - len(df)

print(f"Lignes avec valeurs manquantes supprimees : {missing_rows_removed}")

# ==========================================
# 4. VERIFICATION DES VALEURS NUMERIQUES
# ==========================================

numeric_columns = [
    "year",
    "mileage_km",
    "fiscal_power_cv",
    "price_dt"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

before_numeric = len(df)

df = df.dropna(subset=numeric_columns)

df = df[
    (df["year"] >= 1950) &
    (df["year"] <= 2026) &
    (df["mileage_km"] >= 0) &
    (df["fiscal_power_cv"] > 0) &
    (df["price_dt"] > 0)
]

invalid_rows_removed = before_numeric - len(df)

print(f"Lignes numeriques invalides supprimees : {invalid_rows_removed}")

# ==========================================
# 5. SELECTION DES VARIABLES UTILES
# ==========================================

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

# ==========================================
# 6. SUPPRESSION DES DOUBLONS DU DATASET ML
# ==========================================

before_exact_duplicates = len(df_ml)

# Supprimer les lignes identiques sur toutes les variables ML
df_ml = df_ml.drop_duplicates()

exact_duplicates_removed = before_exact_duplicates - len(df_ml)

print(
    f"Doublons exacts du dataset ML supprimes : "
    f"{exact_duplicates_removed}"
)

# ==========================================
# 7. EXPORT DU DATASET PREPARE
# ==========================================

df_ml.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. RAPPORT FINAL
# ==========================================

print("\n========== DATASET PREPARE ==========")

print("\nApercu :")
print(df_ml.head())

print("\nDimensions finales :", df_ml.shape)

print("\nColonnes utilisees :")
print(df_ml.columns.tolist())

print("\nValeurs manquantes :")
print(df_ml.isna().sum())

print("\nDoublons restants :", df_ml.duplicated().sum())

print("\nStatistiques de la variable cible :")
print(df_ml[target].describe())

print("\nDataset prepare enregistre avec succes !")
print("Fichier :", OUTPUT_FILE)
