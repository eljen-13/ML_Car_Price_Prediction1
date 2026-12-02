
import pandas as pd

df = pd.read_csv("data/dataset_voitures_tunisie.csv")

print("========== APERCU DU DATASET ==========")
print(df.head())

print("\n========== DIMENSIONS ==========")
print(df.shape)

print("\n========== TYPES DES COLONNES ==========")
print(df.info())

print("\n========== VALEURS MANQUANTES ==========")
print(df.isnull().sum())

print("\n========== DOUBLONS ==========")
print("Doublons complets :", df.duplicated().sum())
print("URLs dupliquees :", df["source_url"].duplicated().sum())

print("\n========== STATISTIQUES NUMERIQUES ==========")
print(df[["year", "mileage_km", "fiscal_power_cv", "price_dt"]].describe())

print("\n========== REPARTITION DES MARQUES ==========")
print(df["brand"].value_counts())

print("\n========== REPARTITION DES CARBURANTS ==========")
print(df["fuel"].value_counts())

print("\n========== REPARTITION DES TRANSMISSIONS ==========")
print(df["transmission"].value_counts())

print("\n========== VERIFICATION DES PRIX ==========")
print(df.sort_values("price_dt")[["brand", "model", "year", "price_dt"]])

print("\n========== VERIFICATION TERMINEE ==========")
